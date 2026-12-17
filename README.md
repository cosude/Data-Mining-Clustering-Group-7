# Data Mining Project: Clustering using DBSCAN++ - Group 7

**Reference Paper:** J. Jang and H. Jiang, *"DBSCAN++: Towards Fast and Scalable Density Clustering,"* Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97:3019–3029, 2019.  
**Original Paper PDF:** [`paper/paper.pdf`](paper/paper.pdf)  
**Project Report:** [`Report.pdf`](Report.pdf)  
**Weights & Biases Project:** [Data-Mining-Group-7-Clustering](https://forge.coreweave.com/wandb/khanghuynh19102006-university-of-science-ho-chi-minh-un/Data-Mining-Group-7-Clustering)

## 1. Team Members & Task Allocation

<table>
  <thead>
    <tr>
      <th>Student ID</th>
      <th>Full Name</th>
      <th>Category</th>
      <th>Assigned Tasks</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="10">24127179</td>
      <td rowspan="10">Huynh Gia Khang</td>
      <td rowspan="6"><strong>Report</strong></td>
      <td>Abstract</td>
    </tr>
    <tr><td>Introduction</td></tr>
    <tr><td>Related Works</td></tr>
    <tr><td>Main Contributions</td></tr>
    <tr><td>Experimental Setup</td></tr>
    <tr><td>Replication Results</td></tr>
    <tr>
      <td rowspan="4"><strong>Code</strong></td>
      <td>Dataset Downloading &amp; Preprocessing</td>
    </tr>
    <tr><td>Replication Experiments: Notebooks 01–03</td></tr>
    <tr><td>Evaluation on New Datasets: Notebook 05</td></tr>
    <tr></tr>
    <tr>
      <td rowspan="7">24127549</td>
      <td rowspan="7">Le Pham Minh Thu</td>
      <td rowspan="5"><strong>Report</strong></td>
      <td>Proposed Solution</td>
    </tr>
    <tr><td>Evaluation</td></tr>
    <tr><td>Ablation Study</td></tr>
    <tr><td>Evaluation on New Datasets</td></tr>
    <tr><td>Conclusions</td></tr>
    <tr>
      <td rowspan="2"><strong>Code</strong></td>
      <td>DBSCAN++ Implementation</td>
    </tr>
    <tr><td>Ablation Study: Notebook 04</td></tr>
  </tbody>
</table>

## 2. Experiment Index (Notebooks, Google Colab & Weights & Biases)

All experiments were originally designed for online notebook execution and migrated to **Google Colab**. All official runs, hyperparameters, seeds, metrics, tables, and plots are publicly tracked on the [W&B Project Dashboard](https://forge.coreweave.com/wandb/khanghuynh19102006-university-of-science-ho-chi-minh-un/Data-Mining-Group-7-Clustering).

| Notebook | Description | Google Colab | W&B Run Name & Link |
| :--- | :--- | :-: | :--- |
| [`01_hyperparameter_robustness.ipynb`](notebooks/01_hyperparameter_robustness.ipynb) | Reproduces Figures 6 and 7 of the paper| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cosude/Data-Mining-Clustering-Group-7/blob/main/notebooks/01_hyperparameter_robustness.ipynb) | [`exp01_robustness`](https://forge.coreweave.com/wandb/khanghuynh19102006-university-of-science-ho-chi-minh-un/Data-Mining-Group-7-Clustering/runs/vrv14b98) |
| [`02_runtime_and_scalability.ipynb`](notebooks/02_runtime_and_scalability.ipynb) | Reproduces Figures 8 and 1 of the paper| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cosude/Data-Mining-Clustering-Group-7/blob/main/notebooks/02_runtime_and_scalability.ipynb) | [`exp02_runtime_scalability`](<PASTE_EXP02_WANDB_RUN_URL>) |
| [`03_tradeoff_and_outliers.ipynb`](notebooks/03_tradeoff_and_outliers.ipynb) | Reproduces Figures 4 and Lemma 1 of the paper| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cosude/Data-Mining-Clustering-Group-7/blob/main/notebooks/03_tradeoff_and_outliers.ipynb) | [`exp03_tradeoff_outliers`](<PASTE_EXP03_WANDB_RUN_URL>) |
| [`04_ablation_study.ipynb`](notebooks/04_ablation_study.ipynb) | Ablation study on DBSCAN++ initialization strategy, subsample ratio $p$ and radius/assignment behavior.| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cosude/Data-Mining-Clustering-Group-7/blob/main/notebooks/04_ablation_study.ipynb) | [`exp04_ablation_study`](<PASTE_EXP04_WANDB_RUN_URL>) |
| [`05_new_dataset.ipynb`](notebooks/05_new_dataset.ipynb) | Generalization on 3 new Kaggle datasets| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cosude/Data-Mining-Clustering-Group-7/blob/main/notebooks/05_new_dataset.ipynb) | [`exp05_all_kaggle`](<PASTE_EXP05_WANDB_RUN_URL>) |

> **Global Seed:** `RANDOM_STATE = 42` across all notebooks (multi-seed Uniform trials use `42 + offset`).

## 3. Repository Structure

```text
clustering/
├── data/                                   # Local cache for auto-downloaded datasets (gitignored)
│   └── .gitkeep
├── notebooks/                              # Experiment notebooks
│   ├── 01_hyperparameter_robustness.ipynb
│   ├── 02_runtime_and_scalability.ipynb
│   ├── 03_tradeoff_and_outliers.ipynb
│   ├── 04_ablation_study.ipynb
│   └── 05_new_dataset.ipynb
├── paper/
│   └── paper.pdf                           # Original DBSCAN++ paper (Jang & Jiang, 2019)
├── results/
│   ├── figures/                            # Exported PDF & PNG plots used in Report.pdf
│   └── tables/                             # Exported CSV & LaTeX tables used in Report.pdf
├── src/
│   ├── data.py                             # Datasets from the original paper
│   ├── download_kaggle_datasets.py         # Kaggle datasets & preprocessing
│   ├── metrics.py                          # Supervised & unsupervised clustering metrics
│   ├── model.py                            # Implementation of DBSCAN++ (Uniform & K-Center)
│   └── utils.py                            # Timing, figure/table export, and W&B helpers
├── .gitignore
├── README.md
├── references.bib                          # BibTeX bibliography
├── Report.pdf                              # Final compiled report
├── Report.tex                              # Report LaTeX source
└── requirements.txt                        # Python dependencies

```

## 4. Datasets

All datasets are downloaded and cached automatically into `data/cache/` when running the notebooks via `src/data.py` and `src/download_kaggle_datasets.py`—no manual download is required.

### 4.1. Original Paper Benchmarks (Experiments 01–03)

Fetched automatically from **scikit-learn**, **OpenML**, and the **UCI Machine Learning Repository**:

* **Evaluated (A–K):** Iris, Wine, Spambase (`spam`, full $n=4{,}601$), Image Segmentation (`images`), MNIST (60,000 samples projected to 20D PCA), Libras Movement (`libras`), Mobile Price (`mobile`), Zoo, Seeds, Letter Recognition (`letters`), and Phonemes.
* **Omitted due to workstation $O(n^2 D)$ KD-tree limits:** Fashion-MNIST ($60{,}000 \times 784$) and CelebA are excluded from the Experiment 02 timing table; large-$n$ scalability is evaluated up to $n=2^{17}$ ($131{,}072$) on the synthetic 3D Gaussian mixture benchmark.

### 4.2. New Kaggle Datasets (Experiment 05)

Fetched automatically via `kagglehub` (`src/download_kaggle_datasets.py`), standardized with `StandardScaler`, and capped at `MAX_SAMPLES = 10,000` (stratified):

* **Dry Bean Dataset** — Kaggle (`muratkokludataset/dry-bean-dataset`), $D=16$, 7 classes.
* **Human Activity Recognition with Smartphones** — Kaggle (`uciml/human-activity-recognition-with-smartphones`), 561 features reduced to 20D PCA, 6 classes.
* **Stellar Classification Dataset (SDSS17)** — Kaggle (`fedesoriano/stellar-classification-dataset-sdss17`), 3 classes.

*(Verify the exact slugs in `src/download_kaggle_datasets.py` if any dataset source differs.)*

---

## 5. Setup & Running Instructions

### Option A: Run on Google Colab

1. Click any **Open in Colab** badge in Section 2.
2. Run the **Setup** cell first—it automatically clones this public repository and installs any missing packages (`wandb`, `kagglehub`, `openpyxl`).
3. Notebooks `02` and `03` reuse the optimal $\varepsilon$ values exported by notebook `01` (`results/tables/exp01_fig7_comparison.csv`). On Colab, set `SAVE_RESULTS_TO_DRIVE = True` in notebooks `01`–`03` and run `01` first, or rely on the pre-exported CSV already committed in `results/tables/`.
4. By default, `LOG_WANDB = False` is recommended for **Run All** so execution does not pause for W&B authentication.

### Option B: Run Locally

```bash
git clone [https://github.com/cosude/Data-Mining-Clustering-Group-7.git](https://github.com/cosude/Data-Mining-Clustering-Group-7.git)
cd Data-Mining-Clustering-Group-7

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt

```

To log new runs to Weights & Biases locally, authenticate once before setting `LOG_WANDB = True` in the notebook:

```bash
wandb login

```

Then launch Jupyter / VS Code and run the notebooks in order (`01` through `05`).