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
        # Experiment 01: Hyperparameter Robustness & Peak Clustering Performance

        Reproduces **Figure 6** ($\varepsilon$-sweep robustness) and **Figure 7** (best ARI/AMI
        scores under optimal tuning) from *DBSCAN++: Towards Fast and Scalable Density Clustering*
        (Jang & Jiang, 2019).

        **Experimental Protocol:**
        1. Fix $\text{minPts} = 10$ across all algorithms and datasets.
        2. Evaluate **DBSCAN** (`sklearn.cluster.DBSCAN`), **DBSCAN++ (Uniform)** (averaged over
           multiple random seeds), and **DBSCAN++ (K-Center)** using the paper's subsample size $m$.
        3. Sweep $\varepsilon \in [\varepsilon_{\min}, \varepsilon_{\max}]$ matching Figure 6, record
           peak **ARI** and **AMI**, and compute **relative deviation** against Figure 7.
        4. Report additional rubric metrics (**NMI**, **ACC**, **Silhouette**, **Davies-Bouldin**,
           **Calinski-Harabasz**) at each algorithm's best $\varepsilon$.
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
    from src.metrics import evaluate_clustering, relative_deviation
    from src.model import DBSCANPP
    from src.utils import (
        PAPER_FIG7_SCORES,
        save_figure,
        save_table,
        time_call_ms,
        wandb_run,
    )

    # Weights & Biases configuration (public project)
    WANDB_ENTITY = "khanghuynh19102006-university-of-science-ho-chi-minh-un"
    WANDB_PROJECT = "Data-Mining-Group-7-Clustering"

    MIN_PTS = 10
    RANDOM_STATE = 42
    FAST_DATASETS = ["iris", "wine", "zoo", "seeds", "images", "libras", "mobile"]

    return (
        ACCURACY_DATASETS,
        DBSCAN,
        DBSCANPP,
        FAST_DATASETS,
        MIN_PTS,
        PAPER_FIG7_SCORES,
        RANDOM_STATE,
        WANDB_ENTITY,
        WANDB_PROJECT,
        evaluate_clustering,
        load_dataset,
        np,
        pd,
        plt,
        relative_deviation,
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
            "Medium Suite (9 datasets, excludes MNIST & Letters)": "medium",
            "Full Paper Suite (All 11 accuracy datasets A–K)": "full",
        },
        value="Fast Preview (7 small/medium datasets)",
        label="Dataset Suite",
    )
    n_eps_ui = mo.ui.slider(
        start=10, stop=60, step=5, value=25, label="Number of ε grid points"
    )
    n_runs_ui = mo.ui.slider(
        start=1, stop=10, step=1, value=5, label="Uniform init seeds (paper = 10)"
    )
    wandb_ui = mo.ui.checkbox(value=False, label="Log run to Weights & Biases")
    export_ui = mo.ui.checkbox(
        value=True, label="Export IEEE figures & LaTeX tables to results/"
    )

    mo.vstack(
        [
            mo.md("### Experiment Configuration"),
            mo.hstack([preset_ui, n_eps_ui, n_runs_ui], justify="start", gap=2),
            mo.hstack([wandb_ui, export_ui], justify="start", gap=2),
        ]
    )
    return export_ui, n_eps_ui, n_runs_ui, preset_ui, wandb_ui


@app.cell
def _(ACCURACY_DATASETS, FAST_DATASETS, preset_ui):
    if preset_ui.value == "fast":
        selected_datasets = FAST_DATASETS
    elif preset_ui.value == "medium":
        selected_datasets = [
            d for d in ACCURACY_DATASETS if d not in ("mnist", "letters")
        ]
    else:
        selected_datasets = ACCURACY_DATASETS
    return (selected_datasets,)


@app.cell
def _(
    DBSCAN,
    DBSCANPP,
    MIN_PTS,
    PAPER_FIG7_SCORES,
    RANDOM_STATE,
    evaluate_clustering,
    load_dataset,
    np,
    relative_deviation,
    time_call_ms,
):
    def run_dataset_sweep(
        dataset_name: str, n_eps: int, n_uniform_runs: int
    ) -> tuple[list[dict], list[dict]]:
        """Run epsilon sweep for DBSCAN, DBSCAN++ Uniform, and DBSCAN++ K-Center.

        Args:
            dataset_name: Canonical dataset key from ``src.data``.
            n_eps: Number of evenly spaced epsilon values in ``[eps_min, eps_max]``.
            n_uniform_runs: Number of random seeds averaged for Uniform init.

        Returns:
            Tuple ``(sweep_rows, summary_rows)`` containing per-epsilon curve data
            and best-epsilon summary metrics compared against Figure 7.
        """
        X, y, meta = load_dataset(dataset_name, random_state=RANDOM_STATE)
        eps_start = max(float(meta.eps_min), 1e-3)
        eps_grid = np.linspace(eps_start, float(meta.eps_max), n_eps)

        sweep_rows: list[dict] = []
        best_tracker: dict[str, dict] = {}

        for eps in eps_grid:
            eps_val = float(eps)

            # 1. Baseline DBSCAN (deterministic)
            db_labels, db_ms = time_call_ms(
                lambda e=eps_val: DBSCAN(eps=e, min_samples=MIN_PTS).fit_predict(X)
            )
            db_metrics = evaluate_clustering(
                X, db_labels, y, include_unsupervised=False
            )
            sweep_rows.append(
                {
                    "dataset": dataset_name,
                    "code": meta.code,
                    "algorithm": "dbscan",
                    "eps": eps_val,
                    "ari": db_metrics["ari"],
                    "ami": db_metrics["ami"],
                    "ari_se": 0.0,
                    "ami_se": 0.0,
                    "runtime_ms": db_ms,
                }
            )
            if (
                "dbscan" not in best_tracker
                or db_metrics["ari"] > best_tracker["dbscan"]["ari"]
            ):
                best_tracker["dbscan"] = {
                    "eps": eps_val,
                    "ari": db_metrics["ari"],
                    "ami": db_metrics["ami"],
                    "labels": db_labels,
                    "runtime_ms": db_ms,
                    "ari_se": 0.0,
                    "ami_se": 0.0,
                }

            # 2. DBSCAN++ Uniform (averaged over n_uniform_runs seeds)
            uni_aris, uni_amis, uni_times = [], [], []
            last_uni_labels = None
            for seed_offset in range(n_uniform_runs):
                seed = RANDOM_STATE + seed_offset
                u_labels, u_ms = time_call_ms(
                    lambda e=eps_val, s=seed: DBSCANPP(
                        eps=e,
                        min_pts=MIN_PTS,
                        m=meta.paper_m,
                        init="uniform",
                        random_state=s,
                    ).fit_predict(X)
                )
                u_metrics = evaluate_clustering(
                    X, u_labels, y, include_unsupervised=False
                )
                uni_aris.append(u_metrics["ari"])
                uni_amis.append(u_metrics["ami"])
                uni_times.append(u_ms)
                last_uni_labels = u_labels

            mean_ari = float(np.mean(uni_aris))
            mean_ami = float(np.mean(uni_amis))
            se_ari = float(np.std(uni_aris, ddof=1) / np.sqrt(n_uniform_runs)) if n_uniform_runs > 1 else 0.0
            se_ami = float(np.std(uni_amis, ddof=1) / np.sqrt(n_uniform_runs)) if n_uniform_runs > 1 else 0.0
            mean_ms = float(np.mean(uni_times))

            sweep_rows.append(
                {
                    "dataset": dataset_name,
                    "code": meta.code,
                    "algorithm": "uniform",
                    "eps": eps_val,
                    "ari": mean_ari,
                    "ami": mean_ami,
                    "ari_se": se_ari,
                    "ami_se": se_ami,
                    "runtime_ms": mean_ms,
                }
            )
            if (
                "uniform" not in best_tracker
                or mean_ari > best_tracker["uniform"]["ari"]
            ):
                best_tracker["uniform"] = {
                    "eps": eps_val,
                    "ari": mean_ari,
                    "ami": mean_ami,
                    "labels": last_uni_labels,
                    "runtime_ms": mean_ms,
                    "ari_se": se_ari,
                    "ami_se": se_ami,
                }

            # 3. DBSCAN++ K-Center (deterministic)
            kc_labels, kc_ms = time_call_ms(
                lambda e=eps_val: DBSCANPP(
                    eps=e,
                    min_pts=MIN_PTS,
                    m=meta.paper_m,
                    init="kcenter",
                    random_state=RANDOM_STATE,
                ).fit_predict(X)
            )
            kc_metrics = evaluate_clustering(
                X, kc_labels, y, include_unsupervised=False
            )
            sweep_rows.append(
                {
                    "dataset": dataset_name,
                    "code": meta.code,
                    "algorithm": "kcenter",
                    "eps": eps_val,
                    "ari": kc_metrics["ari"],
                    "ami": kc_metrics["ami"],
                    "ari_se": 0.0,
                    "ami_se": 0.0,
                    "runtime_ms": kc_ms,
                }
            )
            if (
                "kcenter" not in best_tracker
                or kc_metrics["ari"] > best_tracker["kcenter"]["ari"]
            ):
                best_tracker["kcenter"] = {
                    "eps": eps_val,
                    "ari": kc_metrics["ari"],
                    "ami": kc_metrics["ami"],
                    "labels": kc_labels,
                    "runtime_ms": kc_ms,
                    "ari_se": 0.0,
                    "ami_se": 0.0,
                }

        # Compute full rubric metrics once per algorithm at its best epsilon
        summary_rows: list[dict] = []
        paper_ref = PAPER_FIG7_SCORES[dataset_name]

        for algo in ("dbscan", "uniform", "kcenter"):
            best = best_tracker[algo]
            full_m = evaluate_clustering(
                X,
                best["labels"],
                y,
                include_unsupervised=True,
                random_state=RANDOM_STATE,
            )
            ref_ari = paper_ref[algo]["ari"]
            ref_ami = paper_ref[algo]["ami"]

            summary_rows.append(
                {
                    "code": meta.code,
                    "dataset": dataset_name,
                    "algorithm": algo,
                    "best_eps": best["eps"],
                    "ari": best["ari"],
                    "paper_ari": ref_ari,
                    "ari_rel_dev_pct": 100.0 * relative_deviation(best["ari"], ref_ari),
                    "ami": best["ami"],
                    "paper_ami": ref_ami,
                    "ami_rel_dev_pct": 100.0 * relative_deviation(best["ami"], ref_ami),
                    "nmi": full_m["nmi"],
                    "acc": full_m["acc"],
                    "silhouette": full_m["silhouette"],
                    "davies_bouldin": full_m["davies_bouldin"],
                    "calinski_harabasz": full_m["calinski_harabasz"],
                    "n_clusters": int(full_m["n_clusters"]),
                    "n_outliers": int(full_m["n_outliers"]),
                    "runtime_ms": best["runtime_ms"],
                }
            )

        return sweep_rows, summary_rows

    return (run_dataset_sweep,)


@app.cell
def _(
    MIN_PTS,
    RANDOM_STATE,
    WANDB_ENTITY,
    WANDB_PROJECT,
    n_eps_ui,
    n_runs_ui,
    pd,
    preset_ui,
    run_dataset_sweep,
    selected_datasets,
    wandb_run,
    wandb_ui,
):
    all_sweep_rows: list[dict] = []
    all_summary_rows: list[dict] = []

    run_config = {
        "preset": preset_ui.value,
        "datasets": selected_datasets,
        "min_pts": MIN_PTS,
        "n_eps": n_eps_ui.value,
        "n_uniform_runs": n_runs_ui.value,
        "random_state": RANDOM_STATE,
    }

    with wandb_run(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=f"exp01_robustness_{preset_ui.value}",
        group="01_hyperparameter_robustness",
        config=run_config,
        enabled=wandb_ui.value,
    ) as run:
        for ds in selected_datasets:
            s_rows, sum_rows = run_dataset_sweep(
                ds, n_eps=n_eps_ui.value, n_uniform_runs=n_runs_ui.value
            )
            all_sweep_rows.extend(s_rows)
            all_summary_rows.extend(sum_rows)

            for r in sum_rows:
                prefix = f"{ds}/{r['algorithm']}"
                run.log(
                    {
                        f"{prefix}/best_ari": r["ari"],
                        f"{prefix}/best_ami": r["ami"],
                        f"{prefix}/ari_rel_dev_pct": r["ari_rel_dev_pct"],
                        f"{prefix}/nmi": r["nmi"],
                        f"{prefix}/acc": r["acc"],
                        f"{prefix}/silhouette": r["silhouette"],
                        f"{prefix}/runtime_ms": r["runtime_ms"],
                    }
                )

        sweep_df = pd.DataFrame(all_sweep_rows)
        summary_df = pd.DataFrame(all_summary_rows)

        if wandb_ui.value and run.url is not None:
            import wandb

            run.log({"fig7_summary_table": wandb.Table(dataframe=summary_df)})

        wandb_url = run.url

    return summary_df, sweep_df, wandb_url


@app.cell
def _(export_ui, mo, save_table, summary_df, wandb_url):
    export_note = ""
    if export_ui.value:
        csv_p, tex_p = save_table(
            summary_df,
            filename="exp01_fig7_comparison",
            caption="Peak clustering performance compared with Figure 7 of Jang \\& Jiang (2019).",
            label="tab:fig7_comparison",
        )
        export_note = f"Saved table to `{csv_p.name}` and `{tex_p.name}` in `results/tables/`."

    wb_note = (
        f"Logged to W&B: [{wandb_url}]({wandb_url})"
        if wandb_url
        else "W&B logging disabled (enable checkbox above to log official runs)."
    )

    mo.vstack(
        [
            mo.md("## Results: Figure 7 Comparison & Full Rubric Metrics"),
            mo.md(f"{wb_note}  \n{export_note}"),
            mo.ui.table(summary_df.round(4)),
        ]
    )
    return


@app.cell
def _(export_ui, mo, plt, save_figure, selected_datasets, sweep_df):
    n_ds = len(selected_datasets)
    fig_robustness, axes = plt.subplots(
        nrows=n_ds,
        ncols=2,
        figsize=(10.5, max(2.4 * n_ds, 4.0)),
        squeeze=False,
    )

    style_map = {
        "dbscan": {"color": "#1f77b4", "label": "DBSCAN", "lw": 1.6},
        "uniform": {"color": "#2ca02c", "label": "DBSCAN++ (Uniform)", "lw": 1.6},
        "kcenter": {"color": "#d62728", "label": "DBSCAN++ (K-Center)", "lw": 1.6},
    }

    for _row_idx, _ds in enumerate(selected_datasets):
        _ds_df = sweep_df[sweep_df["dataset"] == _ds]
        _code = _ds_df["code"].iloc[0]

        for col_idx, (metric_col, metric_title) in enumerate(
            [("ari", "Adjusted Rand Index (ARI)"), ("ami", "Adjusted Mutual Info (AMI)")]
        ):
            ax = axes[_row_idx, col_idx]
            for algo in ("dbscan", "uniform", "kcenter"):
                sub = _ds_df[_ds_df["algorithm"] == algo].sort_values("eps")
                st = style_map[algo]
                ax.plot(
                    sub["eps"],
                    sub[metric_col],
                    color=st["color"],
                    linewidth=st["lw"],
                    label=st["label"],
                )
                se_col = f"{metric_col}_se"
                if algo == "uniform" and sub[se_col].max() > 0:
                    ax.fill_between(
                        sub["eps"],
                        sub[metric_col] - sub[se_col],
                        sub[metric_col] + sub[se_col],
                        color=st["color"],
                        alpha=0.18,
                    )

            if _row_idx == 0:
                ax.set_title(metric_title, fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"({_code}) {_ds}", fontsize=9, fontweight="bold")
            if _row_idx == n_ds - 1:
                ax.set_xlabel(r"$\varepsilon$", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig_robustness.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig_robustness.tight_layout(rect=(0, 0, 1, 0.985))

    fig_note = ""
    if export_ui.value:
        png_p, pdf_p = save_figure(fig_robustness, "exp01_fig6_eps_robustness")
        fig_note = f"Saved figure to `{png_p.name}` and `{pdf_p.name}` in `results/figures/`."

    mo.vstack(
        [
            mo.md("## Results: Figure 6 Hyperparameter Robustness Curves"),
            mo.md(fig_note),
            fig_robustness,
        ]
    )
    return (fig_robustness,)


@app.cell
def _(mo):
    mo.md(
        """
        ## Notes for Discrepancy Analysis (Chapter 4)

        * **Core-point connectivity nuance:** Check whether the final from-scratch `DBSCANPP`
          connects core points purely by pairwise distance $\\le \\varepsilon$ (Section 3.1) or
          also via shared non-core border points (Algorithm 2). Small differences in edge rules
          shift the saturation $\\varepsilon$ on dense datasets.
        * **Paper typos in reference tables:**
          * `(C) spam`: Figure 7 accidentally duplicates the exact numbers from `(B) wine`
            (`0.2851 / 0.3587`), whereas Figure 6(C) shows ARI peaking near `0.14`. Additionally,
            standard UCI Spambase has $n=4{,}601$ vs. $n=1{,}401$ in Figure 3.
          * `(I) seeds`: Figure 3 lists $D=19, c=7$ (copied from `(D) images`); true UCI Seeds
            has $D=7, c=3$.
        """
    )
    return


if __name__ == "__main__":
    app.run()