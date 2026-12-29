# Host Gingival Transcriptomics & Biomarker Discovery in Periodontitis

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2CA02C?style=flat-square)

An end-to-end, patient-isolated computational biology pipeline for differential gene expression (DGE), background-controlled pathway enrichment, and diagnostic biomarker modeling in human periodontitis gingival tissue across three NCBI GEO cohorts (`GSE10334`, `GSE16134`, `GSE23586`).

---

## Pipeline Architecture & Isolation Audit

```mermaid
flowchart LR
    A["NCBI GEO Raw Data\nGPL570 (21,655 genes)"] --> B["GSE10334 Discovery\n(n = 247, 90 patients)"]
    A --> C["GSE16134 Expanded\n(n = 310, 120 patients)"]
    A --> D["GSE23586 Japan Lab\n(n = 6, 3 paired patients)"]
    B --> E["Patient-Blocked OLS DGE\n& Array-Background Enrichr"]
    C --> F["Exact Patient-ID Filter\nRemove 90 shared patients\nKeep 30 unseen (n = 66)"]
    E --> G["StratifiedGroupKFold CV\nLASSO · XGBoost · PyTorch MLP"]
    F --> G
    D --> G
```

### Methodological Safeguards
* **Patient-Blocked Differential Expression:** Because `GSE10334` contains multiple biopsies per individual (`247` biopsies across `90` patients), DGE uses an exact patient fixed-effects linear model ($\text{Expression}_{ij} = \alpha_i + \beta \cdot \text{Disease}_{ij} + \varepsilon_{ij}$ via Frisch–Waugh–Lovell demeaning) with Benjamini–Hochberg FDR correction. Within-patient contrast auditing confirms **`64/90` patients** contributed both healthy and diseased biopsies (`26` Periodontitis-only, `0` Healthy-only), so those 64 paired individuals identify the within-patient disease estimate. Pathway enrichment uses all `21,655` measured GPL570 genes as the custom background.
* **Patient-Level Isolation & Provenance Audit:** Internal validation uses 5-fold `StratifiedGroupKFold` grouped by `patient_id` (`0` shared patients across train/val folds) with inside-fold DGE feature selection (top 200 genes) and training-only `StandardScaler`. The `GSE16134` holdout excludes all `90` `GSE10334` patients by exact Patient ID (`244` biopsies removed; `66` biopsies retained from `30` unseen patients: `6` healthy, `60` diseased). Cross-cohort expression provenance auditing (`results/patient_provenance_audit.csv`) verifies that **`90/90` shared Patient IDs** match at full-transcriptome Pearson $r \ge 0.99$ (`median r = 0.9987`, `min r = 0.9984`), confirming the shared IDs represent the same individuals rather than coincidental numbering.
* **Inside-Loop Label-Shuffle Sanity Check:** A 100-iteration permutation test that re-runs patient-blocked gene selection on shuffled training labels yielded a mean holdout AUC of **`0.458 ± 0.194`** (verifying target-alignment sanity; patient isolation is enforced separately by ID grouping).

---

## 3-Tier Model Benchmark

All models were trained strictly on `GSE10334` using inside-fold patient-blocked OLS selection (top 200 genes) and training-only `StandardScaler` fitting. Because the unseen holdout is heavily imbalanced (`60` diseased vs. `6` healthy), **1,000× patient-clustered bootstrap 95% CIs**, raw healthy-sample hits (`X/6`), **Balanced Accuracy**, **Macro-F1**, and **MCC** are reported alongside ROC-AUC.

| Model | Grouped 5-Fold CV AUC (`GSE10334`, 90 pts) | Holdout AUC [Cluster 95% CI] (`GSE16134`, 30 pts, n=66) | Holdout Healthy / Diseased Hits (t=0.5) | Holdout BalAcc / Macro-F1 / MCC | Exploratory Cross-Lab (`GSE23586`, 3 pts, n=6) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LASSO (L1)** | `0.921 ± 0.059` | `0.925 [0.75, 1.00]` | `2/6` / `60/60` | `0.67 / 0.73 / 0.56` | `AUC = 1.00 (Bal = 1.00)` |
| **XGBoost** | `0.916 ± 0.057` | `0.994 [0.96, 1.00]` | `1/6` / `60/60` | `0.58 / 0.62 / 0.39` | `AUC = 1.00 (Bal = 0.83)` |
| **PyTorch MLP** | `0.907 ± 0.061` | `0.850 [0.53, 1.00]` | `5/6` / `57/60` | `0.89 / 0.84 / 0.69` | `AUC = 1.00 (Bal = 1.00)` |

> **Takeaway:** All three model families perform comparably under patient-grouped CV (`0.907–0.921`), and overlapping patient-clustered CIs on `GSE16134` mean no single model can be declared a statistical winner. At the default `0.5` probability threshold, healthy biopsies are frequently missed by `XGBoost` (`1/6` correct) and `LASSO` (`2/6` correct), whereas the `PyTorch MLP` classifies `5/6` healthy biopsies correctly—though with only 6 healthy samples, threshold-level differences are too small to draw firm conclusions. `LASSO` distills `21,655` genes into a compact **23-gene panel** (top weighted markers: `HECTD1`, `NGEF`, `COQ2`, `NIP7`, `LOC100506314`, `CTD-2124B8.2`, `CD200`, `MIR143HG`).

---

## Limitations

* **Holdout Imbalance & Sample Size:** After removing all 90 shared patients from `GSE16134`, the remaining 30 unseen patients contribute `60` diseased and only `6` healthy biopsies. Patient-clustered CIs are wide, and performance differences between models are not statistically decisive.
* **Exploratory Cross-Lab Cohort (`GSE23586`, 3 paired patients, n = 6):** `GSE23586` contains 3 healthy and 3 diseased biopsies from 3 patients (Osaka University) and serves as an exploratory cross-lab check rather than a powered external validation.
* **Transductive Cross-Lab Scaling:** Per-cohort z-scoring is applied to `GSE23586` to remove inter-lab microarray intensity offsets; this uses the test cohort's own mean and standard deviation and implicitly assumes a comparable class mix.
* **Iterative Method Refinement:** The preprocessing, patient-blocking, and validation design were revised after inspecting initial holdout results (for example, uncovering hidden patient overlap and calibration issues). As a result, `GSE16134` is no longer a completely untouched, single-shot holdout; evaluating the locked pipeline on a new independent gingival transcriptomics cohort is the strongest next step.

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
      <sub><b>C.</b> ROC comparison with patient-clustered 95% CIs (GSE16134, 30 unseen patients)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/lasso_biomarker_panel.png" alt="LASSO Biomarker Panel" width="100%"/><br/>
      <sub><b>D.</b> Top weighted genes in the 23-gene LASSO panel</sub>
    </td>
  </tr>
</table>

---

## Reproducibility

Tested on **Python 3.15.3** with exact pinned versions in `../requirements.txt` (note: `numpy==2.6.0` requires Python 3.12+). Downloads ~150 MB from NCBI GEO and runs in ~1–2 minutes.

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
│   └── biomarker_panel.py     # StratifiedGroupKFold CV, Patient-ID holdout isolation, cluster bootstrap CIs
└── results/
    ├── metrics_summary.json   # Full 3-tier metrics, cluster CIs, patient audit & permutation results
    ├── biomarker_panel_genes.csv
    ├── dge_results_GSE10334.csv
    ├── pathway_enrichment_GSE10334.csv
    └── *.png                  # High-DPI publication figures
```

**All 6 Pipeline Integrity Gates Passed (Separated from Performance Metrics):**
1. **CV patient-group isolation:** `0` shared patients across `StratifiedGroupKFold` train/validation folds.
2. **Holdout Patient-ID isolation:** Removed `244/310` biopsies from the 90 shared patients; kept `n = 66` (`30` unseen patients: `H = 6`, `P = 60`).
3. **GSE23586 paired patients:** Verified `n = 6` biopsies across `3` paired patients (max $r = 0.8885$ vs. training).
4. **Secondary correlation audit:** `GSE16134` max $r$ dropped `0.9988 → 0.9887`.
5. **Inside-loop label-shuffle sanity (`100×`):** Mean shuffled AUC = `0.458 ± 0.194` (target alignment check).
6. **Saved output artifacts:** All figures and result tables verified on disk.

</details>

---

## Frequently Asked Questions (FAQ)

<details>
<summary><b>Why were 244 biopsies removed from GSE16134?</b></summary>

`GSE16134` (`310` biopsies, `120` patients) is an expanded cohort from the same Columbia University group that published `GSE10334` (`247` biopsies, `90` patients). Although the two cohorts share zero GSM accession IDs, parsing the GEO metadata reveals that all `90` patients from `GSE10334` reappear in `GSE16134`. Excluding those `90` patients by exact Patient ID removes `244` biopsies and isolates the `30` genuinely unseen patients (`n = 66`).
</details>

<details>
<summary><b>Why use patient-blocked OLS, StratifiedGroupKFold, and patient-clustered bootstrap?</b></summary>

Each patient contributes multiple gingival biopsies (typically 2–3 diseased and 1 healthy). Treating biopsies as independent inflates degrees of freedom in DGE, leaks patient identity across CV folds, and makes bootstrap confidence intervals artificially narrow. Patient-blocked fixed-effects OLS, `StratifiedGroupKFold`, and resampling the 30 holdout patients as clusters keep all inference aligned to the patient level.
</details>

<details>
<summary><b>Why does XGBoost have 0.994 holdout AUC but only 1/6 healthy biopsies correct?</b></summary>

ROC-AUC measures rank ordering across all thresholds, whereas hard predictions evaluate a fixed `0.5` probability cutoff. On an imbalanced holdout (`60` diseased, `6` healthy), `XGBoost` ranks diseased biopsies cleanly above healthy ones but assigns probabilities above `0.5` to 5 of the 6 healthy biopsies—highlighting why threshold calibration and imbalance-aware metrics matter clinically.
</details>

<details>
<summary><b>Why aren't the raw or processed gene expression CSVs uploaded here?</b></summary>

Raw and processed GEO matrices exceed ~150 MB and are excluded via `.gitignore` to keep the repository lightweight. Running `python run_pipeline.py` automatically downloads the cohorts from NCBI GEO, parses Patient IDs, and reproduces all tables and figures locally.
</details>

---

## AI-Assisted Development Disclosure

* **Scope of AI Use:** Large Language Models (LLMs) were used as an interactive coding and documentation assistant to accelerate Python/PyTorch scaffolding, refactoring, visualization code, and README formatting.
* **Human Ownership & Verification:** All research questions, clinical and biological interpretations, methodological choices, and code acceptance decisions are owned by the author. Every script was executed locally on real NCBI GEO cohorts and audited against patient-level isolation checks, inside-fold modeling, and external peer-style critique rather than accepting generated code or initial metrics at face value.