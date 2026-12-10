import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Experiment 02: Runtime Benchmark & Synthetic Scalability

    Reproduces **Figure 8** (wall-clock runtime comparison across real datasets A–M)
    and **Figure 1** (scalability on a mixture of four 3D Gaussians as $n$ grows) from
    *DBSCAN++: Towards Fast and Scalable Density Clustering* (Jang & Jiang, 2019).

    **Experimental Protocol:**
    1. **Real-Dataset Runtimes (Fig. 8):** Fix $\text{minPts} = 10$ and use each algorithm's
       optimal $\varepsilon$ from Experiment 01 (if available) or the Figure 6 midpoint.
       Measure mean runtime (ms) and standard error across repeated trials, and compare
       both raw runtime and speedup ratios against Figure 8.
    2. **Synthetic Scalability (Fig. 1):** Generate mixtures of four 3D Gaussians for
       $n = 2^{k}$ and time **DBSCAN** vs. **DBSCAN++ (Uniform & K-Center)** with
       $m = p \cdot n^{D/(D+4)}$ ($D = 3$) to verify sub-quadratic scaling.
    """)


@app.cell
def _():
    import sys
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.cluster import DBSCAN

    from src.data import (
        ACCURACY_DATASETS,
        ALL_PAPER_DATASETS,
        load_dataset,
        make_gaussian_mixture_3d,
    )
    from src.model import DBSCANPP, compute_subsample_size
    from src.utils import (
        PAPER_FIG8_RUNTIMES_MS,
        TABLES_DIR,
        save_figure,
        save_table,
        time_call_ms,
        wandb_run,
    )
    from src.metrics import relative_deviation

    WANDB_ENTITY = "khanghuynh19102006-university-of-science-ho-chi-minh-un"
    WANDB_PROJECT = "Data-Mining-Group-7-Clustering"

    MIN_PTS = 10
    RANDOM_STATE = 42
    FAST_DATASETS = ["iris", "wine", "zoo", "seeds", "images", "libras", "mobile"]

    # Fallback epsilon for runtime-only datasets (L, M) not swept in Fig. 6
    RUNTIME_ONLY_EPS = {
        "fashion_mnist": 1500.0,
        "celeb_a": 4.0,
    }
    return (
        ACCURACY_DATASETS,
        ALL_PAPER_DATASETS,
        DBSCAN,
        DBSCANPP,
        FAST_DATASETS,
        MIN_PTS,
        PAPER_FIG8_RUNTIMES_MS,
        RANDOM_STATE,
        RUNTIME_ONLY_EPS,
        TABLES_DIR,
        WANDB_ENTITY,
        WANDB_PROJECT,
        compute_subsample_size,
        load_dataset,
        make_gaussian_mixture_3d,
        np,
        pd,
        plt,
        save_figure,
        save_table,
        time_call_ms,
        wandb_run,
    )


@app.cell
def _(mo):
    preset_ui = mo.ui.dropdown(
        options={
            "Fast Preview (7 small/medium datasets)": "fast",
            "Medium Suite (9 datasets, excludes MNIST/Letters/L/M)": "medium",
            "Accuracy Suite (11 datasets A–K)": "accuracy",
            "Full Paper Suite (All 13 datasets A–M)": "full",
        },
        value="Fast Preview (7 small/medium datasets)",
        label="Fig. 8 Dataset Suite",
    )
    n_repeats_ui = mo.ui.slider(
        start=3, stop=10, step=1, value=5, label="Timing repeats per algorithm"
    )
    min_exp_ui = mo.ui.slider(
        start=10, stop=14, step=1, value=10, label="Fig. 1 min log2(n)"
    )
    max_exp_ui = mo.ui.slider(
        start=13, stop=19, step=1, value=15, label="Fig. 1 max log2(n)"
    )
    scale_p_ui = mo.ui.slider(
        start=0.05, stop=0.30, step=0.05, value=0.10, label="Fig. 1 subsample scale p"
    )
    wandb_ui = mo.ui.checkbox(value=False, label="Log run to Weights & Biases")
    export_ui = mo.ui.checkbox(
        value=True, label="Export IEEE figures & LaTeX tables to results/"
    )

    mo.vstack(
        [
            mo.md("### Experiment Configuration"),
            mo.hstack([preset_ui, n_repeats_ui], justify="start", gap=2),
            mo.hstack([min_exp_ui, max_exp_ui, scale_p_ui], justify="start", gap=2),
            mo.hstack([wandb_ui, export_ui], justify="start", gap=2),
        ]
    )
    return (
        export_ui,
        max_exp_ui,
        min_exp_ui,
        n_repeats_ui,
        preset_ui,
        scale_p_ui,
        wandb_ui,
    )


@app.cell
def _(
    ACCURACY_DATASETS,
    ALL_PAPER_DATASETS,
    FAST_DATASETS,
    TABLES_DIR,
    pd,
    preset_ui,
):
    if preset_ui.value == "fast":
        selected_datasets = FAST_DATASETS
    elif preset_ui.value == "medium":
        selected_datasets = [
            _d for _d in ACCURACY_DATASETS if _d not in ("mnist", "letters")
        ]
    elif preset_ui.value == "accuracy":
        selected_datasets = ACCURACY_DATASETS
    else:
        selected_datasets = ALL_PAPER_DATASETS

    # Reuse optimal epsilon values from Experiment 01 if available
    best_eps_lookup: dict[tuple[str, str], float] = {}
    _exp01_csv = TABLES_DIR / "exp01_fig7_comparison.csv"
    if _exp01_csv.exists():
        _df01 = pd.read_csv(_exp01_csv)
        for _, _row in _df01.iterrows():
            best_eps_lookup[(str(_row["dataset"]), str(_row["algorithm"]))] = float(
                _row["best_eps"]
            )
    return best_eps_lookup, selected_datasets


@app.cell
def _(
    DBSCAN,
    DBSCANPP,
    MIN_PTS,
    PAPER_FIG8_RUNTIMES_MS,
    RANDOM_STATE,
    RUNTIME_ONLY_EPS,
    compute_subsample_size,
    load_dataset,
    make_gaussian_mixture_3d,
    np,
    time_call_ms,
):
    def benchmark_dataset_runtime(
        dataset_name: str,
        n_repeats: int,
        eps_lookup: dict[tuple[str, str], float],
    ) -> dict:
        """Benchmark mean runtime (ms) and standard error on one dataset (Fig. 8).

        Args:
            dataset_name: Canonical dataset key from ``src.data``.
            n_repeats: Number of timed repetitions per algorithm.
            eps_lookup: Mapping ``(dataset, algorithm) -> best_eps`` from Exp. 01.

        Returns:
            Dictionary with reproduced runtimes, standard errors, paper baselines,
            and speedup ratios.
        """
        X, _, meta = load_dataset(dataset_name, random_state=RANDOM_STATE)

        def _resolve_eps(algo: str) -> float:
            if (dataset_name, algo) in eps_lookup:
                return eps_lookup[(dataset_name, algo)]
            if meta.eps_min is not None and meta.eps_max is not None:
                return float(0.5 * (meta.eps_min + meta.eps_max))
            return float(RUNTIME_ONLY_EPS.get(dataset_name, 1.0))

        eps_db = _resolve_eps("dbscan")
        eps_uni = _resolve_eps("uniform")
        eps_kc = _resolve_eps("kcenter")

        db_times, uni_times, kc_times = [], [], []

        for _r in range(n_repeats):
            _, _t_db = time_call_ms(
                lambda: DBSCAN(eps=eps_db, min_samples=MIN_PTS).fit_predict(X)
            )
            db_times.append(_t_db)

            _seed = RANDOM_STATE + _r
            _, _t_uni = time_call_ms(
                lambda s=_seed: DBSCANPP(
                    eps=eps_uni,
                    min_pts=MIN_PTS,
                    m=meta.paper_m,
                    init="uniform",
                    random_state=s,
                ).fit_predict(X)
            )
            uni_times.append(_t_uni)

            _, _t_kc = time_call_ms(
                lambda: DBSCANPP(
                    eps=eps_kc,
                    min_pts=MIN_PTS,
                    m=meta.paper_m,
                    init="kcenter",
                    random_state=RANDOM_STATE,
                ).fit_predict(X)
            )
            kc_times.append(_t_kc)

        def _mean_se(vals: list[float]) -> tuple[float, float]:
            arr = np.asarray(vals, dtype=np.float64)
            mean_v = float(np.mean(arr))
            se_v = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return mean_v, se_v

        db_ms, db_se = _mean_se(db_times)
        uni_ms, uni_se = _mean_se(uni_times)
        kc_ms, kc_se = _mean_se(kc_times)

        paper_ref = PAPER_FIG8_RUNTIMES_MS[dataset_name]

        return {
            "code": meta.code,
            "dataset": dataset_name,
            "n": int(X.shape[0]),
            "d": int(X.shape[1]),
            "m": int(meta.paper_m),
            "dbscan_ms": db_ms,
            "dbscan_se": db_se,
            "uniform_ms": uni_ms,
            "uniform_se": uni_se,
            "kcenter_ms": kc_ms,
            "kcenter_se": kc_se,
            "speedup_uniform": db_ms / uni_ms if uni_ms > 0 else float("nan"),
            "speedup_kcenter": db_ms / kc_ms if kc_ms > 0 else float("nan"),
            "paper_dbscan_ms": paper_ref["dbscan"],
            "paper_uniform_ms": paper_ref["uniform"],
            "paper_kcenter_ms": paper_ref["kcenter"],
            "paper_speedup_uniform": paper_ref["dbscan"] / paper_ref["uniform"],
            "paper_speedup_kcenter": paper_ref["dbscan"] / paper_ref["kcenter"],
        }

    def run_scalability_benchmark(
        min_exp: int,
        max_exp: int,
        p: float,
        n_repeats: int = 3,
        eps: float = 0.5,
    ) -> list[dict]:
        """Time DBSCAN vs. DBSCAN++ on four 3D Gaussians for n = 2^k (Fig. 1).

        Args:
            min_exp: Starting power of 2 (e.g., 10 for 1,024 samples).
            max_exp: Ending power of 2 (inclusive).
            p: Subsampling scale factor in ``m = p * n^(D / (D + 4))``.
            n_repeats: Repetitions averaged at each sample size.
            eps: Neighborhood radius for the 3D Gaussian mixture.

        Returns:
            List of per-size timing records.
        """
        rows: list[dict] = []
        upper = max(min_exp, max_exp)

        for _exp in range(min_exp, upper + 1):
            _n = 2**_exp
            _X, _ = make_gaussian_mixture_3d(_n, random_state=RANDOM_STATE)
            _m = compute_subsample_size(_n, d=3, p=p)

            _db_t, _uni_t, _kc_t = [], [], []
            for _r in range(n_repeats):
                _, _t1 = time_call_ms(
                    lambda: DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(_X)
                )
                _db_t.append(_t1)

                _seed = RANDOM_STATE + _r
                _, _t2 = time_call_ms(
                    lambda s=_seed: DBSCANPP(
                        eps=eps,
                        min_pts=MIN_PTS,
                        m=_m,
                        init="uniform",
                        random_state=s,
                    ).fit_predict(_X)
                )
                _uni_t.append(_t2)

                _, _t3 = time_call_ms(
                    lambda: DBSCANPP(
                        eps=eps,
                        min_pts=MIN_PTS,
                        m=_m,
                        init="kcenter",
                        random_state=RANDOM_STATE,
                    ).fit_predict(_X)
                )
                _kc_t.append(_t3)

            _db_mean = float(np.mean(_db_t))
            _uni_mean = float(np.mean(_uni_t))
            _kc_mean = float(np.mean(_kc_t))

            rows.append(
                {
                    "log2_n": _exp,
                    "n": _n,
                    "m": _m,
                    "dbscan_ms": _db_mean,
                    "uniform_ms": _uni_mean,
                    "kcenter_ms": _kc_mean,
                    "speedup_uniform": _db_mean / _uni_mean if _uni_mean > 0 else float("nan"),
                    "speedup_kcenter": _db_mean / _kc_mean if _kc_mean > 0 else float("nan"),
                }
            )

        return rows

    return benchmark_dataset_runtime, run_scalability_benchmark


@app.cell
def _(
    MIN_PTS,
    RANDOM_STATE,
    WANDB_ENTITY,
    WANDB_PROJECT,
    benchmark_dataset_runtime,
    best_eps_lookup: dict[tuple[str, str], float],
    max_exp_ui,
    min_exp_ui,
    n_repeats_ui,
    pd,
    preset_ui,
    run_scalability_benchmark,
    scale_p_ui,
    selected_datasets,
    wandb_run,
    wandb_ui,
):
    _runtime_rows: list[dict] = []
    skipped_datasets: list[tuple[str, str]] = []

    _config = {
        "preset": preset_ui.value,
        "datasets": selected_datasets,
        "min_pts": MIN_PTS,
        "n_repeats": n_repeats_ui.value,
        "fig1_min_exp": min_exp_ui.value,
        "fig1_max_exp": max_exp_ui.value,
        "fig1_p": scale_p_ui.value,
        "random_state": RANDOM_STATE,
    }

    with wandb_run(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=f"exp02_runtime_scalability_{preset_ui.value}",
        group="02_runtime_and_scalability",
        config=_config,
        enabled=wandb_ui.value,
    ) as _run:
        for _ds in selected_datasets:
            try:
                _row = benchmark_dataset_runtime(
                    _ds, n_repeats=n_repeats_ui.value, eps_lookup=best_eps_lookup
                )
                _runtime_rows.append(_row)
                _run.log(
                    {
                        f"fig8/{_ds}/dbscan_ms": _row["dbscan_ms"],
                        f"fig8/{_ds}/uniform_ms": _row["uniform_ms"],
                        f"fig8/{_ds}/kcenter_ms": _row["kcenter_ms"],
                        f"fig8/{_ds}/speedup_uniform": _row["speedup_uniform"],
                        f"fig8/{_ds}/speedup_kcenter": _row["speedup_kcenter"],
                    }
                )
            except FileNotFoundError as _exc:
                skipped_datasets.append((_ds, str(_exc)))

        _scale_rows = run_scalability_benchmark(
            min_exp=min_exp_ui.value,
            max_exp=max_exp_ui.value,
            p=scale_p_ui.value,
            n_repeats=min(n_repeats_ui.value, 3),
        )
        for _sr in _scale_rows:
            _run.log(
                {
                    "fig1/n": _sr["n"],
                    "fig1/dbscan_ms": _sr["dbscan_ms"],
                    "fig1/uniform_ms": _sr["uniform_ms"],
                    "fig1/kcenter_ms": _sr["kcenter_ms"],
                }
            )

        runtime_df = pd.DataFrame(_runtime_rows)
        scalability_df = pd.DataFrame(_scale_rows)

        if wandb_ui.value and _run.url is not None:
            import wandb

            _run.log(
                {
                    "fig8_runtime_table": wandb.Table(dataframe=runtime_df),
                    "fig1_scalability_table": wandb.Table(dataframe=scalability_df),
                }
            )

        wandb_url = _run.url
    return runtime_df, scalability_df, skipped_datasets, wandb_url


@app.cell
def _(
    export_ui,
    mo,
    runtime_df,
    save_table,
    skipped_datasets: list[tuple[str, str]],
    wandb_url,
):
    _export_note = ""
    if export_ui.value and not runtime_df.empty:
        _csv_p, _tex_p = save_table(
            runtime_df,
            filename="exp02_fig8_runtimes",
            caption="Wall-clock runtimes (ms) and speedup ratios compared with Figure 8 of Jang \\& Jiang (2019).",
            label="tab:fig8_runtimes",
            float_format="%.2f",
        )
        _export_note = f"Saved table to `{_csv_p.name}` and `{_tex_p.name}` in `results/tables/`."

    _wb_note = (
        f"Logged to W&B: [{wandb_url}]({wandb_url})"
        if wandb_url
        else "W&B logging disabled (enable checkbox above to log official runs)."
    )

    _skip_note = ""
    if skipped_datasets:
        _lines = [f"- `{_k}`: {_msg}" for _k, _msg in skipped_datasets]
        _skip_note = "**Skipped datasets:**\n" + "\n".join(_lines)

    mo.vstack(
        [
            mo.md("## Part A: Real-Dataset Runtimes (Figure 8)"),
            mo.md(f"{_wb_note}  \n{_export_note}"),
            mo.md(_skip_note) if _skip_note else mo.md(""),
            mo.ui.table(runtime_df.round(2)),
        ]
    )


@app.cell
def _(export_ui, mo, np, plt, runtime_df, save_figure):
    fig_runtimes, (_ax1, _ax2) = plt.subplots(
        nrows=1, ncols=2, figsize=(11.5, max(3.6, 0.55 * len(runtime_df)))
    )

    _y = np.arange(len(runtime_df))
    _bar_h = 0.25
    _labels = [f"({_c}) {_d}" for _c, _d in zip(runtime_df["code"], runtime_df["dataset"])]

    # Left panel: Log-scale wall-clock runtime (ms)
    _ax1.barh(_y - _bar_h, runtime_df["dbscan_ms"], height=_bar_h, color="#1f77b4", label="DBSCAN")
    _ax1.barh(_y, runtime_df["uniform_ms"], height=_bar_h, color="#2ca02c", label="DBSCAN++ (Uniform)")
    _ax1.barh(_y + _bar_h, runtime_df["kcenter_ms"], height=_bar_h, color="#d62728", label="DBSCAN++ (K-Center)")
    _ax1.set_xscale("log")
    _ax1.set_yticks(_y)
    _ax1.set_yticklabels(_labels)
    _ax1.invert_yaxis()
    _ax1.set_xlabel("Runtime (ms, log scale)")
    _ax1.set_title("Wall-Clock Runtime Comparison", fontweight="bold")
    _ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    _ax1.legend(frameon=False, fontsize=8)

    # Right panel: Speedup over DBSCAN (ours vs. paper)
    _ax2.barh(_y - 0.15, runtime_df["speedup_uniform"], height=0.3, color="#2ca02c", label="Uniform Speedup (Ours)")
    _ax2.barh(_y + 0.15, runtime_df["speedup_kcenter"], height=0.3, color="#d62728", label="K-Center Speedup (Ours)")
    _ax2.axvline(1.0, color="black", linestyle=":", linewidth=1.1, label="1x (Break-even)")
    _ax2.set_yticks(_y)
    _ax2.set_yticklabels([])
    _ax2.invert_yaxis()
    _ax2.set_xlabel(r"Speedup Factor ($t_{\mathrm{DBSCAN}} / t_{\mathrm{DBSCAN++}}$)")
    _ax2.set_title("Empirical Speedup Over DBSCAN", fontweight="bold")
    _ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    _ax2.legend(frameon=False, fontsize=8)

    fig_runtimes.tight_layout()

    _note = ""
    if export_ui.value and not runtime_df.empty:
        _png_p, _pdf_p = save_figure(fig_runtimes, "exp02_fig8_runtimes")
        _note = f"Saved figure to `{_png_p.name}` and `{_pdf_p.name}` in `results/figures/`."

    mo.vstack([mo.md(_note), fig_runtimes])


@app.cell
def _(export_ui, mo, plt, save_figure, save_table, scalability_df):
    fig_scalability, _ax = plt.subplots(figsize=(7.5, 4.5))

    _ax.plot(
        scalability_df["n"],
        scalability_df["dbscan_ms"],
        linestyle="--",
        marker="o",
        color="#1f77b4",
        linewidth=1.8,
        label="DBSCAN",
    )
    _ax.plot(
        scalability_df["n"],
        scalability_df["uniform_ms"],
        linestyle="-",
        marker="s",
        color="#2ca02c",
        linewidth=1.8,
        label="DBSCAN++ (Uniform)",
    )
    _ax.plot(
        scalability_df["n"],
        scalability_df["kcenter_ms"],
        linestyle="-",
        marker="^",
        color="#d62728",
        linewidth=1.8,
        label="DBSCAN++ (K-Center)",
    )

    _ax.set_xscale("log", base=2)
    _ax.set_yscale("log", base=2)
    _ax.set_xlabel(r"Dataset Size $n$ (log$_2$ scale)")
    _ax.set_ylabel(r"Runtime (ms, log$_2$ scale)")
    _ax.set_title("Runtime vs. Dataset Size (Four 3D Gaussians — Fig. 1)", fontweight="bold")
    _ax.grid(True, which="both", linestyle="--", alpha=0.35)
    _ax.legend(frameon=False)
    fig_scalability.tight_layout()

    _notes = []
    if export_ui.value and not scalability_df.empty:
        _png_p, _pdf_p = save_figure(fig_scalability, "exp02_fig1_scalability")
        _csv_p, _tex_p = save_table(
            scalability_df,
            filename="exp02_fig1_scalability",
            caption="Synthetic 3D Gaussian mixture scalability runtimes (ms) reproducing Figure 1.",
            label="tab:fig1_scalability",
            float_format="%.2f",
        )
        _notes.append(f"Saved figure to `{_png_p.name}` / `{_pdf_p.name}`.")
        _notes.append(f"Saved table to `{_csv_p.name}` / `{_tex_p.name}`.")

    mo.vstack(
        [
            mo.md("## Part B: Synthetic Scalability (Figure 1)"),
            mo.md(" ".join(_notes)),
            fig_scalability,
            mo.ui.table(scalability_df.round(2)),
        ]
    )


@app.cell
def _(mo):
    mo.md("""
    ## Notes for Discrepancy Analysis (Chapter 4)

    * **Why raw milliseconds differ from Figure 8:** The original authors implemented DBSCAN++
      in Cython/C++ and timed it on different hardware, whereas `sklearn.cluster.DBSCAN` uses
      Cython ball/KD-trees while our prototype uses `scipy.spatial.cKDTree` with Python-level
      orchestration. Consequently, compare **speedup ratios** ($t_{\\mathrm{DBSCAN}} / t_{\\mathrm{DBSCAN++}}$)
      and **scaling slopes** rather than absolute milliseconds.
    * **Small-$n$ overhead:** On tiny datasets (`iris`, `wine`, `zoo`, `seeds` with $n \\le 210$),
      Python overhead and building two KDTrees can make DBSCAN++ close to or slightly slower than
      Cython `sklearn.DBSCAN`. The theoretical $O(mn)$ vs. $O(n^2)$ gap emerges clearly on larger
      or higher-dimensional datasets (`spam`, `phonemes`, `letters`, `mnist`, and Figure 1 at $n \\ge 2^{14}$).
    * **K-Center vs. Uniform runtime:** Greedy K-Center adds an $O(mn)$ initialization pass before
      density queries, so Uniform is often faster when $m$ is large, while K-Center achieves better
      spatial coverage per sampled point.
    """)


if __name__ == "__main__":
    app.run()
