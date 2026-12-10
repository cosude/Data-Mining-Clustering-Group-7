import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # Experiment 03: Accuracy–Speed Trade-off & Outlier Convergence ($m/n$ Sweep)

        Reproduces **Figure 4** and empirically verifies **Lemma 1** from *DBSCAN++: Towards Fast
        and Scalable Density Clustering* (Jang & Jiang, 2019).

        **Experimental Protocol:**
        1. Fix $\text{minPts} = 10$ and use a **single shared** $\varepsilon$ per dataset
           (DBSCAN's optimal $\varepsilon$ from Experiment 01, or the Figure 6 midpoint fallback),
           as required by **Lemma 1**.
        2. Sweep the subsampling ratio $m/n \in [0.05, 1.0]$ for **DBSCAN++** (Uniform or K-Center).
        3. **Left panel (Outlier Detection):** Compare DBSCAN++ noise count $|N_1|$ against
           DBSCAN noise count $|N_0|$ and verify $N_0 \subseteq N_1$ (Lemma 1).
        4. **Right panel (Accuracy vs. Speed):** Plot **ARI**, **AMI**, and **Runtime (ms)**
           (twin y-axis) as a function of $m/n$.
        """
    )
    return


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

    from src.data import ACCURACY_DATASETS, load_dataset
    from src.metrics import evaluate_clustering
    from src.model import DBSCANPP
    from src.utils import (
        TABLES_DIR,
        save_figure,
        save_table,
        time_call_ms,
        wandb_run,
    )

    WANDB_ENTITY = "khanghuynh19102006-university-of-science-ho-chi-minh-un"
    WANDB_PROJECT = "Data-Mining-Group-7-Clustering"

    MIN_PTS = 10
    RANDOM_STATE = 42
    # Paper Fig. 4 plots 8 real datasets; fast preview uses 6 lightweight ones
    FAST_DATASETS = ["iris", "wine", "zoo", "seeds", "images", "libras"]
    FIG4_EIGHT_DATASETS = [
        "iris",
        "wine",
        "images",
        "libras",
        "mobile",
        "zoo",
        "seeds",
        "phonemes",
    ]

    return (
        ACCURACY_DATASETS,
        DBSCAN,
        DBSCANPP,
        FAST_DATASETS,
        FIG4_EIGHT_DATASETS,
        MIN_PTS,
        RANDOM_STATE,
        TABLES_DIR,
        WANDB_ENTITY,
        WANDB_PROJECT,
        evaluate_clustering,
        load_dataset,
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
            "Fast Preview (6 lightweight datasets)": "fast",
            "Paper Fig. 4 Suite (8 real datasets)": "fig4_8",
            "Full Accuracy Suite (All 11 datasets A–K)": "full",
        },
        value="Fast Preview (6 lightweight datasets)",
        label="Dataset Suite",
    )
    init_ui = mo.ui.dropdown(
        options={
            "K-Center (deterministic)": "kcenter",
            "Uniform (averaged over seeds)": "uniform",
        },
        value="K-Center (deterministic)",
        label="DBSCAN++ Initialization",
    )
    n_ratios_ui = mo.ui.slider(
        start=5, stop=20, step=1, value=10, label="Number of m/n grid points"
    )
    n_seeds_ui = mo.ui.slider(
        start=1, stop=10, step=1, value=5, label="Seeds (Uniform init only)"
    )
    wandb_ui = mo.ui.checkbox(value=False, label="Log run to Weights & Biases")
    export_ui = mo.ui.checkbox(
        value=True, label="Export IEEE figures & LaTeX tables to results/"
    )

    mo.vstack(
        [
            mo.md("### Experiment Configuration"),
            mo.hstack([preset_ui, init_ui], justify="start", gap=2),
            mo.hstack([n_ratios_ui, n_seeds_ui], justify="start", gap=2),
            mo.hstack([wandb_ui, export_ui], justify="start", gap=2),
        ]
    )
    return export_ui, init_ui, n_ratios_ui, n_seeds_ui, preset_ui, wandb_ui


@app.cell
def _(
    ACCURACY_DATASETS,
    FAST_DATASETS,
    FIG4_EIGHT_DATASETS,
    TABLES_DIR,
    pd,
    preset_ui,
):
    if preset_ui.value == "fast":
        selected_datasets = FAST_DATASETS
    elif preset_ui.value == "fig4_8":
        selected_datasets = FIG4_EIGHT_DATASETS
    else:
        selected_datasets = ACCURACY_DATASETS

    # Reuse DBSCAN's optimal epsilon from Exp. 01 so Lemma 1 holds with shared eps
    dbscan_eps_lookup: dict[str, float] = {}
    _exp01_csv = TABLES_DIR / "exp01_fig7_comparison.csv"
    if _exp01_csv.exists():
        _df01 = pd.read_csv(_exp01_csv)
        _db_rows = _df01[_df01["algorithm"] == "dbscan"]
        for _, _row in _db_rows.iterrows():
            dbscan_eps_lookup[str(_row["dataset"])] = float(_row["best_eps"])

    return dbscan_eps_lookup, selected_datasets


@app.cell
def _(
    DBSCAN,
    DBSCANPP,
    MIN_PTS,
    RANDOM_STATE,
    evaluate_clustering,
    load_dataset,
    np,
    time_call_ms,
):
    def run_ratio_sweep(
        dataset_name: str,
        init_method: str,
        n_ratios: int,
        n_seeds: int,
        eps_lookup: dict[str, float],
    ) -> list[dict]:
        """Sweep m/n in [0.05, 1.0] for one dataset and compare against DBSCAN.

        Args:
            dataset_name: Canonical dataset key from ``src.data``.
            init_method: ``"uniform"`` or ``"kcenter"``.
            n_ratios: Number of evenly spaced ``m/n`` values in ``[0.05, 1.0]``.
            n_seeds: Number of random seeds averaged when ``init_method == "uniform"``.
            eps_lookup: Mapping ``dataset -> shared_eps`` from Experiment 01.

        Returns:
            List of per-ratio dictionaries with outlier counts, Lemma 1 subset check,
            ARI, AMI, NMI, and runtime (ms).
        """
        X, y, meta = load_dataset(dataset_name, random_state=RANDOM_STATE)
        n = X.shape[0]

        if dataset_name in eps_lookup:
            eps_shared = eps_lookup[dataset_name]
        else:
            eps_shared = float(0.5 * (meta.eps_min + meta.eps_max))

        # Baseline DBSCAN at the shared epsilon
        db_labels, db_ms = time_call_ms(
            lambda: DBSCAN(eps=eps_shared, min_samples=MIN_PTS).fit_predict(X)
        )
        db_noise_mask = db_labels == -1
        db_outliers = int(np.sum(db_noise_mask))
        db_metrics = evaluate_clustering(X, db_labels, y, include_unsupervised=False)

        ratios = np.linspace(0.05, 1.0, n_ratios)
        repeats = n_seeds if init_method == "uniform" else 1
        rows: list[dict] = []

        for _ratio in ratios:
            _m = max(1, min(n, int(round(float(_ratio) * n))))

            _aris, _amis, _nmis, _times, _outliers_list = [], [], [], [], []
            _lemma1_all_hold = True

            for _r in range(repeats):
                _seed = RANDOM_STATE + _r
                _pred, _ms = time_call_ms(
                    lambda m_val=_m, s=_seed: DBSCANPP(
                        eps=eps_shared,
                        min_pts=MIN_PTS,
                        m=m_val,
                        init=init_method,
                        random_state=s,
                    ).fit_predict(X)
                )
                _m_dict = evaluate_clustering(X, _pred, y, include_unsupervised=False)
                _pred_noise = _pred == -1

                # Verify Lemma 1: every DBSCAN noise point must also be DBSCAN++ noise
                if not bool(np.all(_pred_noise[db_noise_mask])):
                    _lemma1_all_hold = False

                _aris.append(_m_dict["ari"])
                _amis.append(_m_dict["ami"])
                _nmis.append(_m_dict["nmi"])
                _times.append(_ms)
                _outliers_list.append(int(np.sum(_pred_noise)))

            rows.append(
                {
                    "code": meta.code,
                    "dataset": dataset_name,
                    "init": init_method,
                    "eps": eps_shared,
                    "m_ratio": float(_ratio),
                    "m": _m,
                    "n": n,
                    "dbscan_outliers": db_outliers,
                    "dbscanpp_outliers": float(np.mean(_outliers_list)),
                    "outlier_gap": float(np.mean(_outliers_list)) - db_outliers,
                    "lemma1_holds": _lemma1_all_hold,
                    "ari": float(np.mean(_aris)),
                    "ami": float(np.mean(_amis)),
                    "nmi": float(np.mean(_nmis)),
                    "dbscan_ari": db_metrics["ari"],
                    "dbscan_ami": db_metrics["ami"],
                    "runtime_ms": float(np.mean(_times)),
                    "dbscan_ms": db_ms,
                }
            )

        return rows

    return (run_ratio_sweep,)


@app.cell
def _(
    MIN_PTS,
    RANDOM_STATE,
    WANDB_ENTITY,
    WANDB_PROJECT,
    dbscan_eps_lookup,
    init_ui,
    n_ratios_ui,
    n_seeds_ui,
    pd,
    preset_ui,
    run_ratio_sweep,
    selected_datasets,
    wandb_run,
    wandb_ui,
):
    _all_rows: list[dict] = []

    _config = {
        "preset": preset_ui.value,
        "datasets": selected_datasets,
        "init": init_ui.value,
        "min_pts": MIN_PTS,
        "n_ratios": n_ratios_ui.value,
        "n_seeds": n_seeds_ui.value,
        "random_state": RANDOM_STATE,
    }

    with wandb_run(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=f"exp03_tradeoff_{init_ui.value}_{preset_ui.value}",
        group="03_tradeoff_and_outliers",
        config=_config,
        enabled=wandb_ui.value,
    ) as _run:
        for _ds in selected_datasets:
            _rows = run_ratio_sweep(
                dataset_name=_ds,
                init_method=init_ui.value,
                n_ratios=n_ratios_ui.value,
                n_seeds=n_seeds_ui.value,
                eps_lookup=dbscan_eps_lookup,
            )
            _all_rows.extend(_rows)

            for _r in _rows:
                _run.log(
                    {
                        f"{_ds}/m_ratio": _r["m_ratio"],
                        f"{_ds}/dbscanpp_outliers": _r["dbscanpp_outliers"],
                        f"{_ds}/dbscan_outliers": _r["dbscan_outliers"],
                        f"{_ds}/ari": _r["ari"],
                        f"{_ds}/ami": _r["ami"],
                        f"{_ds}/runtime_ms": _r["runtime_ms"],
                        f"{_ds}/lemma1_holds": int(_r["lemma1_holds"]),
                    }
                )

        tradeoff_df = pd.DataFrame(_all_rows)

        if wandb_ui.value and _run.url is not None:
            import wandb

            _run.log({"fig4_tradeoff_table": wandb.Table(dataframe=tradeoff_df)})

        wandb_url = _run.url

    return tradeoff_df, wandb_url


@app.cell
def _(export_ui, init_ui, mo, save_table, tradeoff_df, wandb_url):
    # Compact per-dataset summary at m/n = 0.25 (or closest) and Lemma 1 verification
    _lemma1_pass_rate = 100.0 * float(tradeoff_df["lemma1_holds"].mean())

    _summary_records = []
    for _ds, _grp in tradeoff_df.groupby("dataset", sort=False):
        _idx_quarter = (_grp["m_ratio"] - 0.25).abs().idxmin()
        _row_q = _grp.loc[_idx_quarter]
        _row_full = _grp.iloc[-1]
        _summary_records.append(
            {
                "code": _row_q["code"],
                "dataset": _ds,
                "eps": _row_q["eps"],
                "lemma1_all_hold": bool(_grp["lemma1_holds"].all()),
                "dbscan_outliers": int(_row_q["dbscan_outliers"]),
                "outliers_at_0.25": round(float(_row_q["dbscanpp_outliers"]), 1),
                "outliers_at_1.0": round(float(_row_full["dbscanpp_outliers"]), 1),
                "dbscan_ari": float(_row_q["dbscan_ari"]),
                "ari_at_0.25": float(_row_q["ari"]),
                "ami_at_0.25": float(_row_q["ami"]),
                "runtime_ms_at_0.25": float(_row_q["runtime_ms"]),
                "dbscan_ms": float(_row_q["dbscan_ms"]),
            }
        )

    import pandas as _pd

    summary_df = _pd.DataFrame(_summary_records)

    _export_note = ""
    if export_ui.value:
        _csv_p, _tex_p = save_table(
            summary_df,
            filename=f"exp03_fig4_summary_{init_ui.value}",
            caption=(
                f"Outlier convergence, Lemma 1 verification, and accuracy–speed trade-off "
                f"at $m/n \\approx 0.25$ ({init_ui.value} initialization)."
            ),
            label=f"tab:fig4_tradeoff_{init_ui.value}",
        )
        _export_note = f"Saved table to `{_csv_p.name}` and `{_tex_p.name}` in `results/tables/`."

    _wb_note = (
        f"Logged to W&B: [{wandb_url}]({wandb_url})"
        if wandb_url
        else "W&B logging disabled (enable checkbox above to log official runs)."
    )

    mo.vstack(
        [
            mo.md("## Summary & Lemma 1 Verification"),
            mo.md(
                f"**Lemma 1 ($N_0 \\subseteq N_1$) pass rate:** `{_lemma1_pass_rate:.1f}%` "
                f"across all `{len(tradeoff_df)}` evaluated $(dataset, m/n)$ settings.  \n"
                f"{_wb_note}  \n{_export_note}"
            ),
            mo.ui.table(summary_df.round(4)),
        ]
    )
    return (summary_df,)


@app.cell
def _(export_ui, init_ui, mo, plt, save_figure, selected_datasets, tradeoff_df):
    _n_ds = len(selected_datasets)
    fig_tradeoff, _axes = plt.subplots(
        nrows=_n_ds,
        ncols=2,
        figsize=(11.0, max(2.5 * _n_ds, 4.5)),
        squeeze=False,
    )

    for _row_idx, _ds in enumerate(selected_datasets):
        _sub = tradeoff_df[tradeoff_df["dataset"] == _ds].sort_values("m_ratio")
        _code = _sub["code"].iloc[0]

        # Left panel: Outlier convergence (Lemma 1)
        _ax_l = _axes[_row_idx, 0]
        _ax_l.plot(
            _sub["m_ratio"],
            _sub["dbscanpp_outliers"],
            color="#d62728",
            marker="o",
            markersize=3.5,
            linewidth=1.6,
            label="# DBSCAN++ outliers",
        )
        _ax_l.axhline(
            _sub["dbscan_outliers"].iloc[0],
            color="#1f77b4",
            linestyle="--",
            linewidth=1.5,
            label="# DBSCAN outliers",
        )
        _ax_l.set_ylabel(f"({_code}) {_ds}\nOutliers", fontsize=9, fontweight="bold")
        _ax_l.grid(True, linestyle="--", alpha=0.35)
        if _row_idx == 0:
            _ax_l.set_title("Outlier Detection Convergence (Lemma 1)", fontsize=10.5, fontweight="bold")
            _ax_l.legend(frameon=False, fontsize=8, loc="upper right")
        if _row_idx == _n_ds - 1:
            _ax_l.set_xlabel(r"$m / n$", fontsize=10)

        # Right panel: ARI, AMI (left axis) vs. Runtime ms (right twin axis)
        _ax_r = _axes[_row_idx, 1]
        _ax_t = _ax_r.twinx()

        _l1 = _ax_r.plot(
            _sub["m_ratio"],
            _sub["ari"],
            color="#2ca02c",
            marker="s",
            markersize=3.5,
            linewidth=1.6,
            label="Adj Rand Index",
        )
        _l2 = _ax_r.plot(
            _sub["m_ratio"],
            _sub["ami"],
            color="#9467bd",
            marker="^",
            markersize=3.5,
            linewidth=1.6,
            label="Adj MI Score",
        )
        _l3 = _ax_t.plot(
            _sub["m_ratio"],
            _sub["runtime_ms"],
            color="#ff7f0e",
            linestyle=":",
            linewidth=1.7,
            label="Time (ms)",
        )

        _ax_r.set_ylabel("Score", fontsize=9)
        _ax_t.set_ylabel("Time (ms)", fontsize=8.5, color="#ff7f0e")
        _ax_t.tick_params(axis="y", labelcolor="#ff7f0e", labelsize=8)
        _ax_r.grid(True, linestyle="--", alpha=0.35)

        if _row_idx == 0:
            _ax_r.set_title("Clustering Performance vs. Runtime", fontsize=10.5, fontweight="bold")
            _lines = _l1 + _l2 + _l3
            _labels = [_ln.get_label() for _ln in _lines]
            _ax_r.legend(_lines, _labels, frameon=False, fontsize=8, loc="lower right")
        if _row_idx == _n_ds - 1:
            _ax_r.set_xlabel(r"$m / n$", fontsize=10)

    fig_tradeoff.tight_layout()

    _fig_note = ""
    if export_ui.value:
        _png_p, _pdf_p = save_figure(fig_tradeoff, f"exp03_fig4_tradeoff_{init_ui.value}")
        _fig_note = f"Saved figure to `{_png_p.name}` and `{_pdf_p.name}` in `results/figures/`."

    mo.vstack(
        [
            mo.md("## Results: Figure 4 Reproduction"),
            mo.md(_fig_note),
            fig_tradeoff,
        ]
    )
    return (fig_tradeoff,)


@app.cell
def _(mo):
    mo.md(
        """
        ## Notes for Discrepancy Analysis (Chapter 4)

        * **Lemma 1 verification:** Whenever `DBSCAN` and `DBSCAN++` share identical $\\varepsilon$
          and `minPts`, DBSCAN++'s core points are a strict subset of DBSCAN's core points, so
          `lemma1_holds` should be `True` across 100% of runs (any violation immediately flags a
          floating-point boundary discrepancy such as `<` vs. `<=` in the radius query).
        * **Non-monotonic ARI/AMI at small $m/n$:** As noted in Section 5.2 of the paper, pruning
          core points at moderate $m/n$ can act as a regularizer that breaks tenuous bridges between
          distinct clusters, occasionally yielding higher ARI/AMI than full DBSCAN ($m/n = 1.0$).
        """
    )
    return


if __name__ == "__main__":
    app.run()