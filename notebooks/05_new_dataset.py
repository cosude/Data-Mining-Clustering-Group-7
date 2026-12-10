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
        # Experiment 05: Generalization on New Kaggle Datasets

        Evaluates **DBSCAN** vs. **DBSCAN++ (Uniform & K-Center)** on real-world datasets
        **outside the original paper's 13 benchmarks**, assessing whether DBSCAN++'s
        hyperparameter robustness and speedup generalize to new domains.

        **Experimental Protocol:**
        1. Load the selected Kaggle dataset via `scripts/download_kaggle_datasets.py`
           (standardized with `StandardScaler` so Euclidean neighborhoods are scale-invariant).
        2. Use the **$k$-distance distribution** ($k = \text{minPts} = 10$) to derive a
           principled, data-driven $\varepsilon$ search interval (5th–95th percentile).
        3. Sweep $\varepsilon$ across **DBSCAN**, **DBSCAN++ (Uniform)**, and
           **DBSCAN++ (K-Center)** with $m = p \cdot n^{D/(D+4)}$ ($p \in \{0.1, 0.2, 0.3\}$).
        4. Report all rubric metrics (**ARI**, **AMI**, **NMI**, **ACC**, **Silhouette**,
           **Davies-Bouldin**, **Calinski-Harabasz**), wall-clock runtime, and 2D PCA
           cluster visualizations.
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
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    from src.download_kaggle_datasets import KAGGLE_SPECS, load_kaggle_dataset
    from src.metrics import evaluate_clustering
    from src.model import DBSCANPP, compute_subsample_size
    from src.utils import save_figure, save_table, time_call_ms, wandb_run

    WANDB_ENTITY = "khanghuynh19102006-university-of-science-ho-chi-minh-un"
    WANDB_PROJECT = "Data-Mining-Group-7-Clustering"

    MIN_PTS = 10
    RANDOM_STATE = 42

    return (
        DBSCAN,
        DBSCANPP,
        KAGGLE_SPECS,
        MIN_PTS,
        NearestNeighbors,
        PCA,
        RANDOM_STATE,
        StandardScaler,
        WANDB_ENTITY,
        WANDB_PROJECT,
        compute_subsample_size,
        evaluate_clustering,
        load_kaggle_dataset,
        np,
        pd,
        plt,
        save_figure,
        save_table,
        time_call_ms,
        wandb_run,
    )


@app.cell
def _(KAGGLE_SPECS, mo):
    dataset_ui = mo.ui.dropdown(
        options={spec.title: key for key, spec in KAGGLE_SPECS.items()},
        value=KAGGLE_SPECS["dry_bean"].title,
        label="New Kaggle Dataset",
    )
    max_n_ui = mo.ui.dropdown(
        options={
            "3,000 samples (Fast preview)": 3000,
            "10,000 samples (Medium)": 10000,
            "Full dataset (No cap)": None,
        },
        value="3,000 samples (Fast preview)",
        label="Sample Cap (Stratified)",
    )
    p_ui = mo.ui.slider(
        start=0.1, stop=0.3, step=0.1, value=0.2, label="Subsample factor p"
    )
    n_eps_ui = mo.ui.slider(
        start=10, stop=40, step=5, value=20, label="Number of ε grid points"
    )
    n_seeds_ui = mo.ui.slider(
        start=1, stop=10, step=1, value=5, label="Uniform init seeds"
    )
    pca_dim_ui = mo.ui.dropdown(
        options={
            "None (Raw standardized features)": 0,
            "PCA -> 20D (recommended for 561D HAR)": 20,
        },
        value="None (Raw standardized features)",
        label="Optional PCA Preprocessing",
    )
    wandb_ui = mo.ui.checkbox(value=False, label="Log run to Weights & Biases")
    export_ui = mo.ui.checkbox(
        value=True, label="Export IEEE figures & LaTeX tables to results/"
    )

    mo.vstack(
        [
            mo.md("### Experiment Configuration"),
            mo.hstack([dataset_ui, max_n_ui, pca_dim_ui], justify="start", gap=2),
            mo.hstack([p_ui, n_eps_ui, n_seeds_ui], justify="start", gap=2),
            mo.hstack([wandb_ui, export_ui], justify="start", gap=2),
        ]
    )
    return (
        dataset_ui,
        export_ui,
        max_n_ui,
        n_eps_ui,
        n_seeds_ui,
        p_ui,
        pca_dim_ui,
        wandb_ui,
    )


@app.cell
def _(
    MIN_PTS,
    NearestNeighbors,
    PCA,
    RANDOM_STATE,
    StandardScaler,
    compute_subsample_size,
    dataset_ui,
    load_kaggle_dataset,
    max_n_ui,
    mo,
    np,
    p_ui,
    pca_dim_ui,
):
    _X_raw, y_true, class_names, ds_spec = load_kaggle_dataset(
        dataset_ui.value, max_samples=max_n_ui.value, random_state=RANDOM_STATE
    )

    # Standardize features so Euclidean distance is not dominated by large-scale columns
    X_scaled = StandardScaler().fit_transform(_X_raw)
    if pca_dim_ui.value and pca_dim_ui.value < X_scaled.shape[1]:
        X_work = PCA(n_components=pca_dim_ui.value, random_state=RANDOM_STATE).fit_transform(
            X_scaled
        )
    else:
        X_work = X_scaled

    n_samples, n_features = X_work.shape
    m_val = compute_subsample_size(n_samples, n_features, p=p_ui.value)

    # Compute k-distance curve (k = minPts) to choose a data-driven epsilon range
    _nn = NearestNeighbors(n_neighbors=MIN_PTS).fit(X_work)
    _dists, _ = _nn.kneighbors(X_work)
    k_distances = np.sort(_dists[:, -1])

    eps_low = float(np.percentile(k_distances, 5))
    eps_high = float(np.percentile(k_distances, 95))
    if eps_high <= eps_low:
        eps_high = eps_low * 2.0 + 1e-3

    # 2D projection purely for visualization
    X_vis_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_work)

    _cls_counts = {
        str(class_names[_i]): int(np.sum(y_true == _i))
        for _i in range(len(class_names))
    }

    mo.md(
        f"""
        ### Dataset Profile: {ds_spec.title}
        * **Source:** [{ds_spec.slug}]({ds_spec.url})
        * **Active Shape:** `n = {n_samples:,}`, `D = {n_features}` (PCA={pca_dim_ui.value or 'off'}), `c = {len(class_names)}`
        * **Subsample size:** `m = {m_val:,}` (`m/n = {m_val / n_samples:.3f}`, using $p = {p_ui.value}$)
        * **Data-driven $\\varepsilon$ sweep (5th–95th percentile of {MIN_PTS}-NN distance):** `[{eps_low:.3f}, {eps_high:.3f}]`
        * **Class distribution:** `{_cls_counts}`
        """
    )
    return (
        X_vis_2d,
        X_work,
        class_names,
        ds_spec,
        eps_high,
        eps_low,
        k_distances,
        m_val,
        n_features,
        n_samples,
        y_true,
    )


@app.cell
def _(
    DBSCAN,
    DBSCANPP,
    MIN_PTS,
    RANDOM_STATE,
    WANDB_ENTITY,
    WANDB_PROJECT,
    X_work,
    dataset_ui,
    ds_spec,
    eps_high,
    eps_low,
    evaluate_clustering,
    m_val,
    n_eps_ui,
    n_features,
    n_samples,
    n_seeds_ui,
    np,
    p_ui,
    pca_dim_ui,
    pd,
    time_call_ms,
    wandb_run,
    wandb_ui,
    y_true,
):
    _eps_grid = np.linspace(max(eps_low, 1e-3), eps_high, n_eps_ui.value)
    _sweep_rows: list[dict] = []
    best_results: dict[str, dict] = {}

    _config = {
        "dataset": dataset_ui.value,
        "slug": ds_spec.slug,
        "n": n_samples,
        "d": n_features,
        "m": m_val,
        "p": p_ui.value,
        "pca_dim": pca_dim_ui.value,
        "min_pts": MIN_PTS,
        "n_eps": n_eps_ui.value,
        "n_seeds": n_seeds_ui.value,
        "random_state": RANDOM_STATE,
    }

    with wandb_run(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=f"exp05_{dataset_ui.value}_n{n_samples}_p{p_ui.value}",
        group="05_new_dataset",
        config=_config,
        enabled=wandb_ui.value,
    ) as _run:
        for _eps in _eps_grid:
            _e = float(_eps)

            # 1. DBSCAN
            _db_lbl, _db_ms = time_call_ms(
                lambda e=_e: DBSCAN(eps=e, min_samples=MIN_PTS).fit_predict(X_work)
            )
            _db_m = evaluate_clustering(X_work, _db_lbl, y_true, include_unsupervised=False)
            _sweep_rows.append(
                {
                    "algorithm": "dbscan",
                    "eps": _e,
                    "ari": _db_m["ari"],
                    "ami": _db_m["ami"],
                    "nmi": _db_m["nmi"],
                    "runtime_ms": _db_ms,
                    "n_outliers": _db_m["n_outliers"],
                }
            )
            if "dbscan" not in best_results or _db_m["ari"] > best_results["dbscan"]["ari"]:
                best_results["dbscan"] = {
                    "eps": _e,
                    "ari": _db_m["ari"],
                    "ami": _db_m["ami"],
                    "labels": _db_lbl,
                    "runtime_ms": _db_ms,
                }

            # 2. DBSCAN++ Uniform
            _u_aris, _u_amis, _u_nmis, _u_times, _u_outs = [], [], [], [], []
            _last_u_lbl = None
            for _s_off in range(n_seeds_ui.value):
                _seed = RANDOM_STATE + _s_off
                _u_lbl, _u_ms = time_call_ms(
                    lambda e=_e, s=_seed: DBSCANPP(
                        eps=e,
                        min_pts=MIN_PTS,
                        m=m_val,
                        init="uniform",
                        random_state=s,
                    ).fit_predict(X_work)
                )
                _u_m = evaluate_clustering(X_work, _u_lbl, y_true, include_unsupervised=False)
                _u_aris.append(_u_m["ari"])
                _u_amis.append(_u_m["ami"])
                _u_nmis.append(_u_m["nmi"])
                _u_times.append(_u_ms)
                _u_outs.append(_u_m["n_outliers"])
                _last_u_lbl = _u_lbl

            _mean_u_ari = float(np.mean(_u_aris))
            _mean_u_ami = float(np.mean(_u_amis))
            _mean_u_ms = float(np.mean(_u_times))
            _sweep_rows.append(
                {
                    "algorithm": "uniform",
                    "eps": _e,
                    "ari": _mean_u_ari,
                    "ami": _mean_u_ami,
                    "nmi": float(np.mean(_u_nmis)),
                    "runtime_ms": _mean_u_ms,
                    "n_outliers": float(np.mean(_u_outs)),
                }
            )
            if "uniform" not in best_results or _mean_u_ari > best_results["uniform"]["ari"]:
                best_results["uniform"] = {
                    "eps": _e,
                    "ari": _mean_u_ari,
                    "ami": _mean_u_ami,
                    "labels": _last_u_lbl,
                    "runtime_ms": _mean_u_ms,
                }

            # 3. DBSCAN++ K-Center
            _kc_lbl, _kc_ms = time_call_ms(
                lambda e=_e: DBSCANPP(
                    eps=e,
                    min_pts=MIN_PTS,
                    m=m_val,
                    init="kcenter",
                    random_state=RANDOM_STATE,
                ).fit_predict(X_work)
            )
            _kc_m = evaluate_clustering(X_work, _kc_lbl, y_true, include_unsupervised=False)
            _sweep_rows.append(
                {
                    "algorithm": "kcenter",
                    "eps": _e,
                    "ari": _kc_m["ari"],
                    "ami": _kc_m["ami"],
                    "nmi": _kc_m["nmi"],
                    "runtime_ms": _kc_ms,
                    "n_outliers": _kc_m["n_outliers"],
                }
            )
            if "kcenter" not in best_results or _kc_m["ari"] > best_results["kcenter"]["ari"]:
                best_results["kcenter"] = {
                    "eps": _e,
                    "ari": _kc_m["ari"],
                    "ami": _kc_m["ami"],
                    "labels": _kc_lbl,
                    "runtime_ms": _kc_ms,
                }

        # Evaluate full rubric metrics at each algorithm's best epsilon
        _summary_rows: list[dict] = []
        _db_best_ms = best_results["dbscan"]["runtime_ms"]
        for _algo in ("dbscan", "uniform", "kcenter"):
            _b = best_results[_algo]
            _full = evaluate_clustering(
                X_work,
                _b["labels"],
                y_true,
                include_unsupervised=True,
                random_state=RANDOM_STATE,
            )
            _row = {
                "dataset": dataset_ui.value,
                "algorithm": _algo,
                "best_eps": _b["eps"],
                "ari": _b["ari"],
                "ami": _b["ami"],
                "nmi": _full["nmi"],
                "acc": _full["acc"],
                "silhouette": _full["silhouette"],
                "davies_bouldin": _full["davies_bouldin"],
                "calinski_harabasz": _full["calinski_harabasz"],
                "n_clusters": int(_full["n_clusters"]),
                "n_outliers": int(_full["n_outliers"]),
                "outlier_ratio": _full["outlier_ratio"],
                "runtime_ms": _b["runtime_ms"],
                "speedup_vs_dbscan": _db_best_ms / _b["runtime_ms"]
                if _b["runtime_ms"] > 0
                else float("nan"),
            }
            _summary_rows.append(_row)
            _run.log({f"{_algo}/{_k}": _v for _k, _v in _row.items() if isinstance(_v, (int, float))})

        sweep_df = pd.DataFrame(_sweep_rows)
        summary_df = pd.DataFrame(_summary_rows)

        if wandb_ui.value and _run.url is not None:
            import wandb

            _run.log({"new_dataset_summary": wandb.Table(dataframe=summary_df)})

        wandb_url = _run.url

    return best_results, summary_df, sweep_df, wandb_url


@app.cell
def _(dataset_ui, ds_spec, export_ui, mo, save_table, summary_df, wandb_url):
    _export_note = ""
    if export_ui.value:
        _csv_p, _tex_p = save_table(
            summary_df,
            filename=f"exp05_new_dataset_{dataset_ui.value}",
            caption=f"Clustering performance on new Kaggle dataset: {ds_spec.title}.",
            label=f"tab:exp05_{dataset_ui.value}",
        )
        _export_note = f"Saved table to `{_csv_p.name}` and `{_tex_p.name}` in `results/tables/`."

    _wb_note = (
        f"Logged to W&B: [{wandb_url}]({wandb_url})"
        if wandb_url
        else "W&B logging disabled (enable checkbox above to log official runs)."
    )

    mo.vstack(
        [
            mo.md("## Results: Full Metric Comparison"),
            mo.md(f"{_wb_note}  \n{_export_note}"),
            mo.ui.table(summary_df.round(4)),
        ]
    )
    return


@app.cell
def _(
    MIN_PTS,
    dataset_ui,
    ds_spec,
    eps_high,
    eps_low,
    export_ui,
    k_distances,
    mo,
    plt,
    save_figure,
    sweep_df,
):
    fig_curves, (_ax0, _ax1, _ax2) = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel 1: k-distance elbow curve
    _ax0.plot(k_distances, color="#333333", linewidth=1.4)
    _ax0.axhline(eps_low, color="#888888", linestyle="--", linewidth=1.0, label="5th pct")
    _ax0.axhline(eps_high, color="#888888", linestyle=":", linewidth=1.0, label="95th pct")
    _ax0.set_title(f"{MIN_PTS}-NN Distance Curve", fontweight="bold")
    _ax0.set_xlabel("Points (sorted)")
    _ax0.set_ylabel(r"$k$-distance")
    _ax0.grid(True, linestyle="--", alpha=0.35)
    _ax0.legend(frameon=False, fontsize=8)

    _styles = {
        "dbscan": {"color": "#1f77b4", "label": "DBSCAN"},
        "uniform": {"color": "#2ca02c", "label": "DBSCAN++ (Uniform)"},
        "kcenter": {"color": "#d62728", "label": "DBSCAN++ (K-Center)"},
    }

    for _ax, (_col, _title) in zip(
        (_ax1, _ax2), [("ari", "ARI vs. ε"), ("ami", "AMI vs. ε")]
    ):
        for _algo in ("dbscan", "uniform", "kcenter"):
            _sub = sweep_df[sweep_df["algorithm"] == _algo].sort_values("eps")
            _ax.plot(
                _sub["eps"],
                _sub[_col],
                color=_styles[_algo]["color"],
                linewidth=1.7,
                label=_styles[_algo]["label"],
            )
        _ax.set_title(_title, fontweight="bold")
        _ax.set_xlabel(r"$\varepsilon$")
        _ax.set_ylabel(_col.upper())
        _ax.grid(True, linestyle="--", alpha=0.35)
        _ax.legend(frameon=False, fontsize=8)

    fig_curves.suptitle(f"Experiment 05 — {ds_spec.title}", fontweight="bold", y=1.03)
    fig_curves.tight_layout()

    _note = ""
    if export_ui.value:
        _png_p, _pdf_p = save_figure(fig_curves, f"exp05_curves_{dataset_ui.value}")
        _note = f"Saved figure to `{_png_p.name}` and `{_pdf_p.name}` in `results/figures/`."

    mo.vstack([mo.md("## Results: k-Distance & ε-Robustness"), mo.md(_note), fig_curves])
    return (fig_curves,)


@app.cell
def _(
    X_vis_2d,
    best_results,
    dataset_ui,
    ds_spec,
    export_ui,
    mo,
    plt,
    save_figure,
    y_true,
):
    fig_pca, _axes = plt.subplots(1, 4, figsize=(15.0, 3.6))

    _panels = [
        ("Ground Truth", y_true),
        (f"DBSCAN (ε={best_results['dbscan']['eps']:.2f})", best_results["dbscan"]["labels"]),
        (f"Uniform (ε={best_results['uniform']['eps']:.2f})", best_results["uniform"]["labels"]),
        (f"K-Center (ε={best_results['kcenter']['eps']:.2f})", best_results["kcenter"]["labels"]),
    ]

    for _ax, (_title, _lbls) in zip(_axes, _panels):
        _noise = _lbls == -1
        if _noise.any():
            _ax.scatter(
                X_vis_2d[_noise, 0],
                X_vis_2d[_noise, 1],
                c="#cccccc",
                s=6,
                alpha=0.45,
                label="Noise (-1)",
            )
        _ax.scatter(
            X_vis_2d[~_noise, 0],
            X_vis_2d[~_noise, 1],
            c=_lbls[~_noise],
            cmap="tab10",
            s=8,
            alpha=0.75,
        )
        _ax.set_title(_title, fontsize=9.5, fontweight="bold")
        _ax.set_xlabel("PC1", fontsize=8)
        _ax.set_ylabel("PC2", fontsize=8)
        _ax.grid(True, linestyle="--", alpha=0.25)

    fig_pca.suptitle(f"2D PCA Cluster Projection — {ds_spec.title}", fontweight="bold", y=1.03)
    fig_pca.tight_layout()

    _note = ""
    if export_ui.value:
        _png_p, _pdf_p = save_figure(fig_pca, f"exp05_pca_{dataset_ui.value}")
        _note = f"Saved figure to `{_png_p.name}` and `{_pdf_p.name}` in `results/figures/`."

    mo.vstack([mo.md("## Results: Qualitative 2D PCA Visualization"), mo.md(_note), fig_pca])
    return (fig_pca,)


if __name__ == "__main__":
    app.run()