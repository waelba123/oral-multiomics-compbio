# Host Gingival Transcriptomics & Biomarker Discovery in Periodontitis

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Tabular_ML-189FDD?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LASSO_L1-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Data](https://img.shields.io/badge/Data-NCBI_GEO_(GPL570)-2CA02C?style=flat-square)

An end-to-end, patient-isolated computational biology pipeline for differential gene expression (DGE), background-controlled pathway enrichment, and diagnostic biomarker modeling in human periodontitis gingival tissue across three NCBI GEO cohorts (`GSE10334`, `GSE16134`, `GSE23586`).

---

## Pipeline Architecture & Isolation Audit

```mermaid
flowchart LR
    A["NCBI GEO Raw Data\nGPL570 (21,655 genes)"] --> B["GSE10334 Discovery\n(n = 247, 90 patients)"]
    A --> C["GSE16134 Expanded\n(n = 310, 120 patients)"]
    A --> D["GSE23586 Japan Lab\n(n = 6, exploratory)"]
    B --> E["Patient-Blocked OLS DGE\n& Array-Background Enrichr"]
    C --> F["Exact Patient-ID Filter\nRemove 90 shared patients\nKeep 30 unseen (n = 66)"]
    E --> G["StratifiedGroupKFold CV\nLASSO · XGBoost · PyTorch MLP"]
    F --> G
    D --> G
```

### Methodological Safeguards
* **Patient-Blocked Differential Expression:** Because `GSE10334` contains multiple biopsies per individual (`247` biopsies across `90` patients), DGE uses an exact patient fixed-effects linear model ($\text{Expression}_{ij} = \alpha_i + \beta \cdot \text{Disease}_{ij} + \varepsilon_{ij}$ via Frisch–Waugh–Lovell demeaning) with Benjamini–Hochberg FDR correction rather than assuming independent samples. Pathway enrichment uses all `21,655` measured GPL570 genes as the custom background.
* **Patient-Level Isolation:** Internal validation uses 5-fold `StratifiedGroupKFold` grouped by `patient_id` (`0` shared patients across train/val folds) with inside-fold DGE feature selection (top 200 genes) and training-only `StandardScaler`. The `GSE16134` holdout excludes all `90` `GSE10334` patients by exact Patient ID (`244` biopsies removed; `66` biopsies retained from `30` unseen patients: `6` healthy, `60` diseased), backed by a secondary full-transcriptome correlation check (max $r$: `0.9988 → 0.9887`).
* **Inside-Loop Label-Shuffle Sanity Check:** A 100-iteration permutation test that re-runs patient-blocked gene selection on shuffled training labels yielded a mean holdout AUC of **`0.458 ± 0.194`** (verifying target-alignment sanity; patient isolation is enforced separately by ID grouping).

---

## 3-Tier Model Benchmark

All models were trained strictly on `GSE10334` using inside-fold patient-blocked OLS selection (top 200 genes) and training-only `StandardScaler` fitting. Because the unseen holdout is heavily imbalanced (`60` diseased vs. `6` healthy), imbalance-aware metrics (**Balanced Accuracy**, **Macro-F1**, **MCC**) and **1,000× bootstrap 95% CIs** are reported alongside ROC-AUC.

| Model | Grouped 5-Fold CV AUC (`GSE10334`, 90 pts) | Unseen Holdout AUC [95% CI] (`GSE16134`, 30 pts, n=66) | Holdout BalAcc / Macro-F1 / MCC | Exploratory Cross-Lab (`GSE23586`, n=6) |
| :--- | :---: | :---: | :---: | :---: |
| **LASSO (L1, 23 genes)** | `0.921 ± 0.059` | `0.925 [0.77, 1.00]` | `0.67 / 0.73 / 0.56` | `AUC = 1.00 (Bal = 1.00)` |
| **XGBoost** | `0.916 ± 0.057` | `0.994 [0.97, 1.00]` | `0.58 / 0.62 / 0.39` | `AUC = 1.00 (Bal = 0.83)` |
| **PyTorch MLP** | `0.907 ± 0.061` | `0.850 [0.54, 1.00]` | `0.89 / 0.84 / 0.69` | `AUC = 1.00 (Bal = 1.00)` |

> **Takeaway:** All three model families perform comparably under patient-grouped CV (`0.907–0.921`), and overlapping bootstrap CIs on the `n = 66` holdout mean no single architecture can be declared a statistical winner. Reporting threshold-dependent metrics reveals a clear ranking-vs-calibration trade-off: `XGBoost` achieves the highest holdout ranking AUC (`0.994`) but conservative healthy recall at threshold `0.5` (`BalAcc = 0.58`, `MCC = 0.39`), whereas the `PyTorch MLP` shows lower ranking AUC (`0.850`) but stronger balanced accuracy at default threshold (`BalAcc = 0.89`, `MCC = 0.69`). `LASSO` distills `21,655` genes into a compact **23-gene panel** (top weighted markers: `HECTD1`, `NGEF`, `COQ2`, `NIP7`, `LOC100506314`, `CTD-2124B8.2`, `CD200`, `MIR143HG`).

---

## Limitations

* **Holdout Imbalance & Sample Size:** After removing all 90 shared patients from `GSE16134`, the remaining 30 unseen patients contribute `60` diseased and only `6` healthy biopsies. Confidence intervals are wide, and performance differences between models are not statistically decisive.
* **Exploratory Cross-Lab Cohort (`GSE23586`, n = 6):** `GSE23586` contains only 6 biopsies (`3` healthy, `3` periodontitis) and serves as an exploratory cross-lab check rather than a powered external validation.
* **Transductive Cross-Lab Scaling:** Per-cohort z-scoring is applied to `GSE23586` to remove inter-lab microarray intensity offsets; this uses the test cohort's own mean and standard deviation and implicitly assumes a comparable class mix.

---

## Results Gallery

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/volcano_plot_GSE10334.png" alt="Volcano Plot" width="100%"/><br/>
      <sub><b>A.</b> Patient-blocked DGE on discovery cohort (GSE10334, 90 patients)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/pathway_enrichment_GSE10334.png" alt="Pathway Enrichment" width="100%"/><br/>
      <sub><b>B.</b> Enriched biological pathways (21,655-gene array background)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/roc_comparison_GSE16134.png" alt="ROC Comparison" width="100%"/><br/>
      <sub><b>C.</b> ROC comparison with 95% bootstrap CIs (GSE16134, 30 unseen patients)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/lasso_biomarker_panel.png" alt="LASSO Biomarker Panel" width="100%"/><br/>
      <sub><b>D.</b> Top weighted genes in the 23-gene LASSO panel</sub>
    </td>
  </tr>
</table>

---

## Reproducibility

Tested on **Python 3.15.3** with exact pinned versions in `../requirements.txt` (note: `numpy==2.6.0` requires Python 3.12+).

```bash
cd 02-host-transcriptomics-dge
pip install -r ../requirements.txt
python run_pipeline.py
```

<details>
<summary><b>Project Structure & Integrity Gates (Click to expand)</b></summary>

```text
02-host-transcriptomics-dge/
├── run_pipeline.py            # Single-command reproducible pipeline runner (fails fast on error)
├── src/
│   ├── config.py              # Centralized hyperparameters, paths, logging, and correlation audit
│   ├── fetch_geo.py           # Automated NCBI GEO ingestion, probe-to-gene mapping, Patient-ID parsing
│   ├── dge_enrichment.py      # Patient-blocked fixed-effects OLS DGE & array-background Enrichr
│   └── biomarker_panel.py     # StratifiedGroupKFold CV, Patient-ID holdout isolation, bootstrap CIs
└── results/
    ├── metrics_summary.json   # Full 3-tier metrics, CIs, patient audit & permutation results
    ├── biomarker_panel_genes.csv
    ├── dge_results_GSE10334.csv
    ├── pathway_enrichment_GSE10334.csv
    ├── pipeline.log
    └── *.png                  # High-DPI publication figures
```

**All 5 Pipeline Integrity Gates Passed (Separated from Performance Metrics):**
1. **CV patient-group isolation:** `0` shared patients across `StratifiedGroupKFold` train/validation folds.
2. **Holdout Patient-ID isolation:** Removed `244/310` biopsies from the 90 shared patients; kept `n = 66` (`30` unseen patients: `H = 6`, `P = 60`).
3. **Secondary correlation audit:** `GSE16134` max $r$ dropped `0.9988 → 0.9887`; `GSE23586` max $r = 0.8885$.
4. **Inside-loop label-shuffle sanity (`100×`):** Mean shuffled AUC = `0.458 ± 0.194` (target alignment check).
5. **Saved output artifacts:** All figures, tables, and logs verified on disk.

</details>

---

## Frequently Asked Questions (FAQ)

<details>
<summary><b>Why were 244 biopsies removed from GSE16134?</b></summary>

`GSE16134` (`310` biopsies, `120` patients) is an expanded cohort from the same Columbia University group that published `GSE10334` (`247` biopsies, `90` patients). Although the two cohorts share zero GSM accession IDs, parsing the GEO metadata reveals that all `90` patients from `GSE10334` reappear in `GSE16134`. Excluding those `90` patients by exact Patient ID removes `244` biopsies and isolates the `30` genuinely unseen patients (`n = 66`).
</details>

<details>
<summary><b>Why use patient-blocked OLS and StratifiedGroupKFold instead of standard t-tests and StratifiedKFold?</b></summary>

Each patient in `GSE10334` contributes multiple gingival biopsies (typically 2–3 diseased and 1 healthy). Treating biopsies as independent inflates degrees of freedom in DGE and allows the same patient's tissues to appear in both training and validation folds during CV. Patient-blocked fixed-effects OLS accounts for within-patient correlation, and `StratifiedGroupKFold` guarantees every patient is held out as a complete unit.
</details>

<details>
<summary><b>Why does XGBoost have 0.994 holdout AUC but only 0.58 Balanced Accuracy?</b></summary>

ROC-AUC measures rank ordering across all thresholds, whereas Balanced Accuracy and MCC evaluate hard predictions at the default `0.5` probability cutoff. On an imbalanced holdout (`60` diseased, `6` healthy), `XGBoost` ranks diseased biopsies cleanly above healthy ones but outputs high probabilities for several healthy biopsies—highlighting why threshold calibration and imbalance-aware metrics matter clinically.
</details>

<details>
<summary><b>Why aren't the raw or processed gene expression CSVs uploaded here?</b></summary>

Raw and processed GEO matrices exceed ~150 MB and are excluded via `.gitignore` to keep the repository lightweight. Running `python run_pipeline.py` automatically downloads the cohorts from NCBI GEO, parses Patient IDs, and reproduces all tables, logs, and figures locally.
</details>

---

## AI-Assisted Development Disclosure

* **Scope of AI Use:** Large Language Models (LLMs) were used as an interactive coding and documentation assistant to accelerate Python/PyTorch scaffolding, refactoring, visualization code, and README formatting.
* **Human Ownership & Verification:** All research questions, clinical and biological interpretations, methodological choices, and code acceptance decisions are owned by the author. Every script was executed locally on real NCBI GEO cohorts and audited against patient-level isolation checks, inside-fold modeling, and external peer-style critique rather than accepting generated code or initial metrics at face value.