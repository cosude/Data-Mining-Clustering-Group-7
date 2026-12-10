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
        # Experiment 04: Ablation Study of DBSCAN++ Components

        DBSCAN++ (Jang & Jiang, 2019) differs from DBSCAN in four design choices. Each ablation
        below changes **one** of them while keeping everything else fixed, to measure how much
        each choice contributes to clustering quality.

        | # | Component | Variants compared |
        |---|-----------|-------------------|
        | A1 | Subset selection $S$ | Uniform sampling vs. greedy $K$-center |
        | A2 | Assignment of non-core points | Nearest core point for **all** points (paper) vs. only within $\varepsilon$ (rest = noise) |
        | A3 | Linking radius between core points | $\varepsilon_{\text{clust}} = \lambda \cdot \varepsilon$, $\lambda \in \{0.5, 0.75, 1, 1.5, 2\}$ |
        | A4 | Density threshold | $\text{minPts} \in \{5, 10, 20, 30\}$ (paper fixes 10) |

        **Protocol (same as Experiment 01):**
        1. Subsample size is a fixed ratio $m/n$ (Figure 7 of the paper uses $m/n \in \{0.1, 0.2, 0.3\}$).
        2. Every variant is tuned over the same $\varepsilon$ grid $[\varepsilon_{\min}, \varepsilon_{\max}]$
           from Figure 6, and we report its **peak ARI** (with AMI, cluster count and outlier ratio
           at that $\varepsilon$).
        3. Uniform initialization is averaged over several seeds (standard error reported);
           $K$-center and DBSCAN are deterministic.
        4. The $m/n$ trade-off curve is **not** repeated here: it is covered by Experiment 03.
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
    from sklearn.neighbors import KDTree

    from src.data import ACCURACY_DATASETS, load_dataset
    from src.metrics import evaluate_clustering
    from src.model import DBSCANPP, kcenter_init, uniform_init
    from src.utils import save_figure, save_table, time_call_ms, wandb_run

    # Weights & Biases configuration (public project, shared with Experiment 01)
    WANDB_ENTITY = "khanghuynh19102006-university-of-science-ho-chi-minh-un"
    WANDB_PROJECT = "Data-Mining-Group-7-Clustering"

    MIN_PTS = 10
    RANDOM_STATE = 42
    FAST_DATASETS = ["iris", "wine", "zoo", "seeds", "images", "libras", "mobile"]

    EPS_CLUST_MULTIPLIERS = [0.5, 0.75, 1.0, 1.5, 2.0]
    MIN_PTS_GRID = [5, 10, 20, 30]
    INITS = ("uniform", "kcenter")

    return (
        ACCURACY_DATASETS,
        DBSCAN,
        DBSCANPP,
        EPS_CLUST_MULTIPLIERS,
        FAST_DATASETS,
        INITS,
        KDTree,
        MIN_PTS,
        MIN_PTS_GRID,
        RANDOM_STATE,
        WANDB_ENTITY,
        WANDB_PROJECT,
        evaluate_clustering,
        kcenter_init,
        load_dataset,
        np,
        pd,
        plt,
        save_figure,
        save_table,
        time_call_ms,
        uniform_init,
        wandb_run,
    )


@app.cell
def _(ACCURACY_DATASETS, FAST_DATASETS, mo):
    datasets_ui = mo.ui.multiselect(
        options=ACCURACY_DATASETS,
        value=FAST_DATASETS,
        label="Datasets",
    )
    m_ratio_ui = mo.ui.dropdown(
        options={"0.1": 0.1, "0.2": 0.2, "0.3": 0.3},
        value="0.2",
        label="Subsample ratio m/n",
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
            datasets_ui,
            mo.hstack([m_ratio_ui, n_eps_ui, n_runs_ui], justify="start", gap=2),
            mo.hstack([wandb_ui, export_ui], justify="start", gap=2),
        ]
    )
    return datasets_ui, export_ui, m_ratio_ui, n_eps_ui, n_runs_ui, wandb_ui


@app.cell
def _(DBSCAN, DBSCANPP, KDTree, RANDOM_STATE, evaluate_clustering, np, time_call_ms):
    def make_estimator(
        algo: str,
        eps: float,
        seed: int,
        min_pts: int,
        m_ratio: float = 0.1,
        eps_mult: float = 1.0,
        cluster_outliers: bool = True,
    ):
        """Build DBSCAN (``algo='dbscan'``) or a DBSCAN++ variant for one run."""
        if algo == "dbscan":
            return DBSCAN(eps=eps, min_samples=min_pts)
        return DBSCANPP(
            eps=eps,
            min_pts=min_pts,
            m=m_ratio,
            init=algo,
            random_state=seed,
            eps_clustering=eps_mult * eps,
            cluster_outliers=cluster_outliers,
        )

    def tune_over_eps(
        X: np.ndarray,
        y: np.ndarray,
        eps_grid: np.ndarray,
        algo: str,
        n_uniform_runs: int,
        **variant,
    ) -> dict:
        """Sweep epsilon for one variant and return metrics at its peak ARI.

        Uniform initialization is averaged over ``n_uniform_runs`` seeds at every
        epsilon before picking the best one (same protocol as Experiment 01).

        Args:
            X: Feature matrix.
            y: Ground-truth labels.
            eps_grid: Epsilon values to try.
            algo: ``"dbscan"``, ``"uniform"`` or ``"kcenter"``.
            n_uniform_runs: Number of seeds for uniform initialization.
            **variant: Extra keyword arguments for ``make_estimator``
                (``m_ratio``, ``min_pts``, ``eps_mult``, ``cluster_outliers``).

        Returns:
            Dictionary with ``best_eps``, mean/SE of ARI and AMI, cluster count,
            outlier ratio, core-point count and runtime at the best epsilon.
        """
        n_runs = n_uniform_runs if algo == "uniform" else 1
        seeds = [RANDOM_STATE + k for k in range(n_runs)]
        best: dict | None = None

        for eps in eps_grid:
            per_seed = []
            for seed in seeds:
                est = make_estimator(algo, float(eps), seed, **variant)
                labels, ms = time_call_ms(est.fit_predict, X)
                met = evaluate_clustering(X, labels, y, include_unsupervised=False)
                per_seed.append(
                    {
                        "ari": met["ari"],
                        "ami": met["ami"],
                        "n_clusters": met["n_clusters"],
                        "outlier_ratio": met["outlier_ratio"],
                        "n_core": len(est.core_sample_indices_),
                        "runtime_ms": ms,
                    }
                )
            agg = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0]}
            for k in ("ari", "ami"):
                vals = [r[k] for r in per_seed]
                agg[f"{k}_se"] = (
                    float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                    if len(vals) > 1
                    else 0.0
                )
            agg["best_eps"] = float(eps)
            if best is None or agg["ari"] > best["ari"]:
                best = agg
        return best

    def covering_radius(X: np.ndarray, idx: np.ndarray) -> float:
        """Largest distance from any point of ``X`` to its nearest point in ``X[idx]``.

        This is exactly the objective greedy K-center minimizes, so it measures how
        well a subset ``S`` covers the dataset.
        """
        dist, _ = KDTree(X[idx]).query(X, k=1)
        return float(dist.max())

    return covering_radius, make_estimator, tune_over_eps


@app.cell
def _(
    EPS_CLUST_MULTIPLIERS,
    INITS,
    MIN_PTS,
    MIN_PTS_GRID,
    RANDOM_STATE,
    covering_radius,
    kcenter_init,
    load_dataset,
    np,
    tune_over_eps,
    uniform_init,
):
    def run_ablations(
        dataset_name: str, m_ratio: float, n_eps: int, n_uniform_runs: int
    ) -> dict[str, list[dict]]:
        """Run ablations A1-A4 on one dataset.

        Returns:
            Dictionary mapping ``"A1"``..``"A4"`` to lists of result rows.
        """
        X, y, meta = load_dataset(dataset_name, random_state=RANDOM_STATE)
        eps_start = max(float(meta.eps_min), 1e-3)
        eps_grid = np.linspace(eps_start, float(meta.eps_max), n_eps)
        base = {"dataset": dataset_name, "code": meta.code}
        default = {"m_ratio": m_ratio, "min_pts": MIN_PTS}
        out: dict[str, list[dict]] = {"A1": [], "A2": [], "A3": [], "A4": []}

        # A1: subset selection, plus how well each subset covers the data.
        m_used = min(int(np.ceil(m_ratio * len(X))), len(X))
        for init in INITS:
            if init == "uniform":
                radii = [
                    covering_radius(X, uniform_init(len(X), m_used, RANDOM_STATE + k))
                    for k in range(n_uniform_runs)
                ]
            else:
                radii = [covering_radius(X, kcenter_init(X, m_used))]
            best = tune_over_eps(X, y, eps_grid, init, n_uniform_runs, **default)
            out["A1"].append(
                {
                    **base,
                    "init": init,
                    "m": m_used,
                    "covering_radius": float(np.mean(radii)),
                    "core_fraction": best["n_core"] / m_used,
                    **best,
                }
            )

        # A2: assignment of non-core points (DBSCAN as reference).
        out["A2"].append(
            {
                **base,
                "algorithm": "dbscan",
                "assignment": "dbscan",
                **tune_over_eps(X, y, eps_grid, "dbscan", 1, min_pts=MIN_PTS),
            }
        )
        for init in INITS:
            for cluster_outliers, name in ((True, "all_points"), (False, "within_eps")):
                out["A2"].append(
                    {
                        **base,
                        "algorithm": init,
                        "assignment": name,
                        **tune_over_eps(
                            X,
                            y,
                            eps_grid,
                            init,
                            n_uniform_runs,
                            cluster_outliers=cluster_outliers,
                            **default,
                        ),
                    }
                )

        # A3: linking radius between core points, eps_clustering = mult * eps.
        for init in INITS:
            for mult in EPS_CLUST_MULTIPLIERS:
                out["A3"].append(
                    {
                        **base,
                        "algorithm": init,
                        "eps_mult": mult,
                        **tune_over_eps(
                            X, y, eps_grid, init, n_uniform_runs, eps_mult=mult, **default
                        ),
                    }
                )

        # A4: density threshold minPts, for DBSCAN and both DBSCAN++ variants.
        for algo in ("dbscan", *INITS):
            for mp in MIN_PTS_GRID:
                out["A4"].append(
                    {
                        **base,
                        "algorithm": algo,
                        "min_pts": mp,
                        **tune_over_eps(
                            X,
                            y,
                            eps_grid,
                            algo,
                            n_uniform_runs,
                            m_ratio=m_ratio,
                            min_pts=mp,
                        ),
                    }
                )
        return out

    return (run_ablations,)


@app.cell
def _(
    MIN_PTS,
    RANDOM_STATE,
    WANDB_ENTITY,
    WANDB_PROJECT,
    datasets_ui,
    m_ratio_ui,
    mo,
    n_eps_ui,
    n_runs_ui,
    pd,
    run_ablations,
    wandb_run,
    wandb_ui,
):
    selected_datasets = list(datasets_ui.value)
    all_rows: dict[str, list[dict]] = {"A1": [], "A2": [], "A3": [], "A4": []}

    run_config = {
        "datasets": selected_datasets,
        "m_ratio": m_ratio_ui.value,
        "min_pts": MIN_PTS,
        "n_eps": n_eps_ui.value,
        "n_uniform_runs": n_runs_ui.value,
        "random_state": RANDOM_STATE,
    }

    with wandb_run(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=f"exp04_ablation_m{m_ratio_ui.value}",
        group="04_ablation_study",
        config=run_config,
        enabled=wandb_ui.value,
    ) as run:
        for _ds in mo.status.progress_bar(selected_datasets, title="Ablations"):
            _res = run_ablations(
                _ds,
                m_ratio=m_ratio_ui.value,
                n_eps=n_eps_ui.value,
                n_uniform_runs=n_runs_ui.value,
            )
            for _key, _rows in _res.items():
                all_rows[_key].extend(_rows)
            for _r in _res["A2"]:
                run.log(
                    {
                        f"{_ds}/{_r['algorithm']}/{_r['assignment']}/best_ari": _r["ari"],
                        f"{_ds}/{_r['algorithm']}/{_r['assignment']}/best_ami": _r["ami"],
                    }
                )

        a1_df = pd.DataFrame(all_rows["A1"])
        a2_df = pd.DataFrame(all_rows["A2"])
        a3_df = pd.DataFrame(all_rows["A3"])
        a4_df = pd.DataFrame(all_rows["A4"])

        if wandb_ui.value and run.url is not None:
            import wandb

            for _name, _df in (("A1", a1_df), ("A2", a2_df), ("A3", a3_df), ("A4", a4_df)):
                run.log({f"ablation_{_name}": wandb.Table(dataframe=_df)})

        wandb_url = run.url

    return a1_df, a2_df, a3_df, a4_df, selected_datasets, wandb_url


@app.cell
def _(a1_df, a2_df, a3_df, a4_df, export_ui, mo, save_table, wandb_url):
    _cols = {
        "A1": ["code", "dataset", "init", "m", "covering_radius", "core_fraction",
               "best_eps", "ari", "ari_se", "ami", "n_clusters", "runtime_ms"],
        "A2": ["code", "dataset", "algorithm", "assignment", "best_eps", "ari",
               "ari_se", "ami", "n_clusters", "outlier_ratio"],
        "A3": ["code", "dataset", "algorithm", "eps_mult", "best_eps", "ari",
               "ari_se", "ami", "n_clusters", "outlier_ratio"],
        "A4": ["code", "dataset", "algorithm", "min_pts", "best_eps", "ari",
               "ari_se", "ami", "n_clusters", "outlier_ratio"],
    }
    _captions = {
        "A1": "Ablation A1: uniform vs.\\ greedy $K$-center subset selection.",
        "A2": "Ablation A2: assigning all non-core points vs.\\ keeping far points as noise.",
        "A3": "Ablation A3: linking radius $\\varepsilon_{\\text{clust}} = \\lambda\\varepsilon$.",
        "A4": "Ablation A4: sensitivity to minPts.",
    }
    tables = {
        "A1": a1_df[_cols["A1"]],
        "A2": a2_df[_cols["A2"]],
        "A3": a3_df[_cols["A3"]],
        "A4": a4_df[_cols["A4"]],
    }

    _notes = []
    if export_ui.value:
        for _key, _df in tables.items():
            _csv, _tex = save_table(
                _df,
                filename=f"exp04_ablation_{_key}",
                caption=_captions[_key],
                label=f"tab:ablation_{_key.lower()}",
            )
            _notes.append(f"`{_csv.name}`, `{_tex.name}`")
    _export_note = (
        "Saved tables to `results/tables/`: " + "; ".join(_notes) if _notes else ""
    )
    _wb_note = (
        f"Logged to W&B: [{wandb_url}]({wandb_url})"
        if wandb_url
        else "W&B logging disabled (enable checkbox above to log official runs)."
    )

    mo.vstack(
        [
            mo.md("## Results tables"),
            mo.md(f"{_wb_note}  \n{_export_note}"),
            mo.ui.tabs({_k: mo.ui.table(_v.round(4)) for _k, _v in tables.items()}),
        ]
    )
    return (tables,)


@app.cell
def _(a2_df, export_ui, mo, np, plt, save_figure, selected_datasets):
    # A1 + A2 in one grouped bar chart: peak ARI per dataset and variant.
    _variants = [
        ("dbscan", "dbscan", "DBSCAN", "#1f77b4"),
        ("uniform", "all_points", "Uniform, all points", "#2ca02c"),
        ("uniform", "within_eps", "Uniform, noise kept", "#98df8a"),
        ("kcenter", "all_points", "K-Center, all points", "#d62728"),
        ("kcenter", "within_eps", "K-Center, noise kept", "#ff9896"),
    ]
    _x = np.arange(len(selected_datasets))
    _w = 0.8 / len(_variants)
    fig_init_assign, _ax = plt.subplots(figsize=(10.5, 3.6))
    for _i, (_algo, _assign, _label, _color) in enumerate(_variants):
        _sub = (
            a2_df[(a2_df["algorithm"] == _algo) & (a2_df["assignment"] == _assign)]
            .set_index("dataset")
            .reindex(selected_datasets)
        )
        _ax.bar(
            _x + (_i - (len(_variants) - 1) / 2) * _w,
            _sub["ari"],
            width=_w,
            yerr=_sub["ari_se"],
            capsize=2,
            color=_color,
            label=_label,
        )
    _codes = a2_df.drop_duplicates("dataset").set_index("dataset")["code"]
    _ax.set_xticks(_x, [f"({_codes[_d]}) {_d}" for _d in selected_datasets], fontsize=9)
    _ax.set_ylabel("Peak ARI")
    _ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    _ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig_init_assign.tight_layout()

    _note = ""
    if export_ui.value:
        _png, _pdf = save_figure(fig_init_assign, "exp04_ablation_init_assignment")
        _note = f"Saved figure to `{_png.name}` and `{_pdf.name}` in `results/figures/`."

    mo.vstack(
        [
            mo.md("## A1 + A2: Subset selection and assignment step"),
            mo.md(_note),
            fig_init_assign,
        ]
    )
    return (fig_init_assign,)


@app.cell
def _(a3_df, a4_df, export_ui, mo, plt, save_figure, selected_datasets):
    # A3 and A4 as small multiples: one column per dataset.
    _style = {
        "dbscan": ("DBSCAN", "#1f77b4"),
        "uniform": ("DBSCAN++ (Uniform)", "#2ca02c"),
        "kcenter": ("DBSCAN++ (K-Center)", "#d62728"),
    }
    _n = len(selected_datasets)
    fig_sensitivity, _axes = plt.subplots(
        nrows=2, ncols=_n, figsize=(max(2.2 * _n, 6.0), 4.8), squeeze=False, sharey="row"
    )
    for _j, _ds in enumerate(selected_datasets):
        for _row, (_df, _xcol, _xlabel) in enumerate(
            [(a3_df, "eps_mult", r"$\lambda$"), (a4_df, "min_pts", "minPts")]
        ):
            _ax = _axes[_row, _j]
            _d = _df[_df["dataset"] == _ds]
            for _algo, (_label, _color) in _style.items():
                _s = _d[_d["algorithm"] == _algo].sort_values(_xcol)
                if _s.empty:
                    continue
                _ax.errorbar(
                    _s[_xcol], _s["ari"], yerr=_s["ari_se"], marker="o", ms=3,
                    lw=1.4, capsize=2, color=_color, label=_label,
                )
            if _row == 0:
                _ax.set_title(f"({_d['code'].iloc[0]}) {_ds}", fontsize=9, fontweight="bold")
            _ax.set_xlabel(_xlabel, fontsize=9)
            _ax.grid(True, linestyle="--", alpha=0.35)
    _axes[0, 0].set_ylabel("Peak ARI\n(A3: linking radius)", fontsize=9)
    _axes[1, 0].set_ylabel("Peak ARI\n(A4: minPts)", fontsize=9)
    _h, _l = _axes[1, 0].get_legend_handles_labels()
    fig_sensitivity.legend(_h, _l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig_sensitivity.tight_layout(rect=(0, 0, 1, 0.96))

    _note = ""
    if export_ui.value:
        _png, _pdf = save_figure(fig_sensitivity, "exp04_ablation_sensitivity")
        _note = f"Saved figure to `{_png.name}` and `{_pdf.name}` in `results/figures/`."

    mo.vstack(
        [
            mo.md("## A3 + A4: Linking radius and minPts sensitivity"),
            mo.md(_note),
            fig_sensitivity,
        ]
    )
    return (fig_sensitivity,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## How to read the results

        * **A1:** a smaller `covering_radius` means $S$ covers the data more evenly. If K-center
          has both a smaller radius and a higher peak ARI, its gain comes from better coverage,
          which is the explanation the paper gives in Figure 2.
        * **A2:** `all_points` is the paper's rule (every point joins its nearest core point);
          `within_eps` keeps DBSCAN's outlier semantics. The gap between the two shows how much of
          DBSCAN++'s ARI advantage over DBSCAN comes from forcing every point into a cluster.
        * **A3:** $\lambda = 1$ is the paper's setting. A peak elsewhere means using one radius for
          both density estimation and linking is not optimal on that dataset.
        * **A4:** a flat curve means the method is robust to minPts; the paper only reports
          minPts = 10.
        """
    )
    return


if __name__ == "__main__":
    app.run()
