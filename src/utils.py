"""Shared experiment utilities: paper baselines, timing, W&B logging, and report export.

Centralizes reported reference metrics from Jang & Jiang (2019) (Figures 7 and 8),
safe Weights & Biases session management, wall-clock benchmarking, and automatic
export of CSV/LaTeX tables and publication-ready figures for the IEEE report.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Reference peak scores reported in Figure 7 of Jang & Jiang (2019).
# Note: In the original paper, row (C) spam accidentally duplicates row (B) wine.
PAPER_FIG7_SCORES: Dict[str, Dict[str, Dict[str, float]]] = {
    "iris": {
        "dbscan": {"ari": 0.5681, "ami": 0.5768},
        "uniform": {"ari": 0.6163, "ami": 0.6449},
        "kcenter": {"ari": 0.6634, "ami": 0.7301},
    },
    "wine": {
        "dbscan": {"ari": 0.2851, "ami": 0.3587},
        "uniform": {"ari": 0.3254, "ami": 0.3605},
        "kcenter": {"ari": 0.3694, "ami": 0.4148},
    },
    "spam": {
        "dbscan": {"ari": 0.2851, "ami": 0.3587},
        "uniform": {"ari": 0.3254, "ami": 0.3605},
        "kcenter": {"ari": 0.3694, "ami": 0.4148},
    },
    "images": {
        "dbscan": {"ari": 0.2922, "ami": 0.4938},
        "uniform": {"ari": 0.2701, "ami": 0.4289},
        "kcenter": {"ari": 0.3853, "ami": 0.5600},
    },
    "mnist": {
        "dbscan": {"ari": 0.0844, "ami": 0.1743},
        "uniform": {"ari": 0.1097, "ami": 0.3774},
        "kcenter": {"ari": 0.1416, "ami": 0.3152},
    },
    "libras": {
        "dbscan": {"ari": 0.0939, "ami": 0.2170},
        "uniform": {"ari": 0.1380, "ami": 0.3033},
        "kcenter": {"ari": 0.2095, "ami": 0.4461},
    },
    "mobile": {
        "dbscan": {"ari": 0.0551, "ami": 0.2123},
        "uniform": {"ari": 0.1741, "ami": 0.2585},
        "kcenter": {"ari": 0.1091, "ami": 0.2418},
    },
    "zoo": {
        "dbscan": {"ari": 0.6846, "ami": 0.6347},
        "uniform": {"ari": 0.6729, "ami": 0.6356},
        "kcenter": {"ari": 0.7340, "ami": 0.7456},
    },
    "seeds": {
        "dbscan": {"ari": 0.4041, "ami": 0.4403},
        "uniform": {"ari": 0.4991, "ami": 0.4843},
        "kcenter": {"ari": 0.4402, "ami": 0.5057},
    },
    "letters": {
        "dbscan": {"ari": 0.0623, "ami": 0.3823},
        "uniform": {"ari": 0.0488, "ami": 0.3956},
        "kcenter": {"ari": 0.0901, "ami": 0.3841},
    },
    "phonemes": {
        "dbscan": {"ari": 0.5101, "ami": 0.6475},
        "uniform": {"ari": 0.5541, "ami": 0.6259},
        "kcenter": {"ari": 0.5364, "ami": 0.6452},
    },
}

# Reference runtimes (milliseconds) reported in Figure 8 of Jang & Jiang (2019).
PAPER_FIG8_RUNTIMES_MS: Dict[str, Dict[str, float]] = {
    "iris": {"dbscan": 3.07, "uniform": 1.52, "kcenter": 2.55},
    "wine": {"dbscan": 2.04, "uniform": 1.31, "kcenter": 0.79},
    "spam": {"dbscan": 3308.0, "uniform": 225.86, "kcenter": 442.69},
    "images": {"dbscan": 4.88, "uniform": 1.51, "kcenter": 1.32},
    "mnist": {"dbscan": 1.5e5, "uniform": 3.5e3, "kcenter": 7.0e3},
    "libras": {"dbscan": 37.63, "uniform": 8.20, "kcenter": 9.84},
    "mobile": {"dbscan": 67.05, "uniform": 11.41, "kcenter": 15.23},
    "zoo": {"dbscan": 1.07, "uniform": 0.78, "kcenter": 0.81},
    "seeds": {"dbscan": 1.75, "uniform": 0.91, "kcenter": 0.97},
    "letters": {"dbscan": 1.0e5, "uniform": 5.2e3, "kcenter": 1.5e3},
    "phonemes": {"dbscan": 1.2e4, "uniform": 1.9e3, "kcenter": 1.9e3},
    "fashion_mnist": {"dbscan": 3.9e9, "uniform": 7.4e8, "kcenter": 3.6e8},
    "celeb_a": {"dbscan": 4.1e9, "uniform": 3.1e8, "kcenter": 2.3e8},
}


def time_call_ms(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[Any, float]:
    """Execute a callable and measure its wall-clock runtime in milliseconds.

    Args:
        fn: Callable to execute.
        *args: Positional arguments forwarded to ``fn``.
        **kwargs: Keyword arguments forwarded to ``fn``.

    Returns:
        Tuple ``(result, elapsed_ms)``.
    """
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms


def save_figure(fig: plt.Figure, filename: str, dpi: int = 300) -> Tuple[Path, Path]:
    """Save a Matplotlib figure as both high-DPI PNG and vector PDF for IEEE LaTeX.

    Args:
        fig: Matplotlib ``Figure`` object.
        filename: Base filename without extension (e.g., ``"fig6_eps_sweep"``).
        dpi: Resolution for PNG export.

    Returns:
        Tuple ``(png_path, pdf_path)``.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{filename}.png"
    pdf_path = FIGURES_DIR / f"{filename}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def save_table(
    df: pd.DataFrame,
    filename: str,
    caption: Optional[str] = None,
    label: Optional[str] = None,
    float_format: str = "%.4f",
) -> Tuple[Path, Path]:
    """Export a DataFrame to both CSV and IEEE-ready LaTeX (booktabs) files.

    Args:
        df: Summary DataFrame to export.
        filename: Base filename without extension (e.g., ``"table_fig7_comparison"``).
        caption: Optional LaTeX table caption.
        label: Optional LaTeX ``\\label`` identifier.
        float_format: Format string for floating-point columns.

    Returns:
        Tuple ``(csv_path, tex_path)``.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / f"{filename}.csv"
    tex_path = TABLES_DIR / f"{filename}.tex"
    df.to_csv(csv_path, index=False)
    latex_str = df.to_latex(
        index=False,
        float_format=float_format,
        caption=caption,
        label=label,
        na_rep="--",
    )
    tex_path.write_text(latex_str, encoding="utf-8")
    return csv_path, tex_path


class _NoOpRun:
    """Fallback run object used when W&B logging is disabled."""

    url: Optional[str] = None

    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        return None

    def log_table(self, key: str, dataframe: pd.DataFrame) -> None:
        return None


@contextmanager
def wandb_run(
    project: str,
    name: str,
    group: str,
    entity: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    enabled: bool = False,
) -> Iterator[Any]:
    """Context manager for safe, non-blocking Weights & Biases experiment tracking.

    Automatically falls back to a no-op stub if ``enabled=False``, if ``wandb``
    is not installed, or if no API key / saved netrc login is available (so
    Colab or grader Run-All executions never hang waiting for interactive login).

    Args:
        project: Public W&B project name.
        name: Human-readable run name.
        group: Experiment group name (e.g., ``"exp01_hyperparameter_robustness"``).
        config: Hyperparameter/configuration dictionary to record.
        enabled: Explicit opt-in flag (typically bound to a notebook checkbox).

    Yields:
        Active ``wandb.Run`` object or a ``_NoOpRun`` stub.
    """
    if not enabled:
        yield _NoOpRun()
        return

    try:
        import wandb

        has_key = (
            bool(os.environ.get("WANDB_API_KEY"))
            or (Path.home() / ".netrc").exists()
            or (Path.home() / "_netrc").exists()
        )
        mode = "online" if has_key else "disabled"
        run = wandb.init(
            entity=entity,
            project=project,
            name=name,
            group=group,
            config=config or {},
            mode=mode,
            reinit=True,
        )
        try:
            yield run
        finally:
            run.finish()
    except Exception as exc:
        print(f"W&B init failed: {exc}")
        yield _NoOpRun()