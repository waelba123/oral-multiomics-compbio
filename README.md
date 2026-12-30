# Oral Multi-Omics Computational Biology

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2CA02C?style=flat-square)

**Two complementary, audit-driven analyses of salivary microbiome and gingival transcriptomics in periodontitis.**

Reproducible Python pipelines across separate public cohorts—**salivary 16S rRNA microbiome composition** (`PRJNA774299`) and **host gingival tissue transcriptomics** (`GSE10334`, `GSE16134`, `GSE23586`)—built with explicit confounder, batch-transfer, patient-provenance, and calibration audits. *(Because the two modalities come from independent cohorts rather than the same individuals, these are complementary omics studies rather than paired cross-modal integration.)*

**Navigation:** [Key Lessons](#key-methodological-lessons) · [End-to-End 16S Walkthrough](#featured-end-to-end-walkthrough-salivary-16s-microbiome-prjna774299) · [Host Transcriptomics Audit](#companion-study-host-gingival-transcriptomics-gse10334--gse16134--gse23586) · [Audit Log (`DECISIONS.md`)](DECISIONS.md) · [Quick Start](#quick-start)

---

## Key Methodological Lessons

- **Patient-level separation is essential when multiple biopsies come from one person:** Auditing `GSE16134` against `GSE10334` uncovered `90/90` shared patients (`244` overlapping biopsies) despite zero shared `GSM` sample accession IDs (`median r = 0.9987` across `21,655` genes). Enforcing patient-grouped CV and exact Patient-ID holdout exclusion prevented leaked validation metrics.
- **Sequencing-run effects reduce cross-batch transferability:** In `PRJNA774299`, moving from pooled 5-fold CV (`ROC-AUC 0.859–0.877`) to cross-run batch transfer (`MiSeq Run 1 ↔ Run 2`) dropped ROC-AUC by `0.077–0.158` across every model, showing why random CV alone overstates generalization.
- **Neural networks did not outperform simpler baselines at small sample sizes:** An unsupervised PyTorch autoencoder (`n = 122`) matched linear `PCA + LogReg` in balanced accuracy (`0.78` CV / `0.69` cross-run), and on `90` training patients a PyTorch MLP trailed LASSO and XGBoost in grouped-CV ranking (`0.907` vs. `0.921` / `0.916`) while differing primarily in class-weighted threshold behavior on the imbalanced holdout.

---

## Featured End-to-End Walkthrough: Salivary 16S Microbiome (`PRJNA774299`)

Full scripts and tables live in [`01-oral-microbiome-ml/`](01-oral-microbiome-ml/).

1. **Input Data & Quality Control (`src/fetch_microbiome.py`):** Started from `130` raw salivary 16S amplicon records (`6,096` ASVs). Removed `6` synthetic mock-community controls (`124` unique human `BioSample` IDs, `0` repeat visits) and `2` severe low-depth outliers (`1,647` and `3,120` reads; cutoff `< 10,000`), retaining **`n = 122` unique subjects** (`49` Healthy, `73` Periodontitis). Metadata checks flagged significant confounding by **smoking** (`p = 0.0158`) and **read depth** (`p = 0.032`), while **MiSeq run** was balanced across disease (`p = 0.579`).
2. **Compositional Preprocessing & Confounder-Adjusted Ecology (`src/compositional_stats.py`):** Collapsed ASVs into `241` taxonomic features (`190` resolved `Genus` + `51` explicitly tagged `Higher_Rank_Fallback`), filtered at `≥ 10%` prevalence (`113` features), and applied Centered Log-Ratio (`CLR`, pseudocount `c = 0.5`, verified stable against `c = 0.1` and `1.0` with Spearman `ρ = 0.994–0.997`). Adjusting for smoking, run, and `log10(depth)`, marginal PERMANOVA detected a periodontitis community shift (`R² = 3.75%`, `p = 0.001`; `PERMDISP p = 0.016`, indicating concurrent dispersion differences) and `39` FDR `< 0.05` relative associations (`34` genera, `5` higher-rank fallbacks; led by *Fretibacterium*, *Treponema*, *Oribacterium*, and *Haemophilus*).
3. **Inside-Fold Baselines & Held-Out Batch Evaluation (`src/microbiome_ml.py`):** Prevalence filtering, CLR transformation, and scaling were fit strictly inside training folds (verified via a `100×` inside-loop label-shuffle gate: `AUC = 0.482 ± 0.173`).

| Model | 5-Fold CV AUC [95% CI] | CV BalAcc | Cross-Run AUC [95% CI] | Cross-Run BalAcc | AUC Drop |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Smoking-Only Baseline | `0.576 [0.47, 0.68]` | `0.62` | `0.428 [0.33, 0.53]` | `0.37` | `-0.148` |
| PCA + L2 LogReg | `0.859 [0.79, 0.92]` | `0.78` | `0.782 [0.69, 0.85]` | `0.69` | `-0.077` |
| LASSO (L1, 24 taxa) | `0.870 [0.80, 0.93]` | `0.79` | `0.712 [0.62, 0.80]` | `0.65` | `-0.158` |
| XGBoost | `0.859 [0.79, 0.92]` | `0.81` | `0.743 [0.65, 0.82]` | `0.66` | `-0.116` |
| PyTorch AE + LogReg | `0.877 [0.81, 0.93]` | `0.78` | `0.787 [0.70, 0.86]` | `0.69` | `-0.090` |

4. **Interpretation & Limitation:** Salivary microbiome composition adds `+0.28–0.30` CV ROC-AUC over smoking alone, but cross-run batch shifts erode performance across all models—especially sparse L1 feature selection (`-0.158` AUC)—and the autoencoder offers no practical gain over `PCA + LogReg`. All samples originate from a single center without an independent external cohort.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="01-oral-microbiome-ml/results/aitchison_pca.png" alt="Salivary Microbiome Aitchison PCA" width="100%"/><br/>
      <sub><b>Aitchison (CLR) Ordination:</b> Community structure across disease and confounders (n = 122)</sub>
    </td>
    <td align="center" width="50%">
      <img src="01-oral-microbiome-ml/results/roc_cv_and_crossrun.png" alt="Microbiome CV vs Cross-Run ROC" width="100%"/><br/>
      <sub><b>Batch Transfer Audit:</b> Pooled 5-fold CV vs. MiSeq Run 1 ↔ Run 2 transfer (n = 122)</sub>
    </td>
  </tr>
</table>

---

## Companion Study: Host Gingival Transcriptomics (`GSE10334` / `GSE16134` / `GSE23586`)

Full scripts and tables live in [`02-host-transcriptomics-dge/`](02-host-transcriptomics-dge/).

- **Patient-Blocked DGE & Pathways (`GSE10334`, 247 biopsies / 90 patients):** Fixed-effects within-patient demeaning (`64/90` paired patients) with a `21,655`-gene `GPL570` array background recovers B-cell/plasma-cell activation up and epithelial barrier/keratinization down.
- **Leakage-Audited Holdout & Calibration (`GSE16134` isolated holdout, 66 biopsies / 30 unseen patients):** Under 5-fold `StratifiedGroupKFold` CV (`100×` shuffled-label gate: `AUC = 0.458 ± 0.194`), LASSO (`0.921 ± 0.059`, 23-gene panel), XGBoost (`0.916 ± 0.057`), and a class-weighted PyTorch MLP (`0.907 ± 0.061`) perform similarly. On the imbalanced unseen-patient holdout (`6` Healthy, `60` Periodontitis), holdout ROC-AUC spans `0.850–0.994` with wide patient-clustered 95% CIs, exposing a sharp ranking-versus-calibration split at the default `0.5` threshold: **Healthy hits** are `1/6` for XGBoost (`AUC 0.994`, `BalAcc 0.58`) and `2/6` for LASSO (`AUC 0.925`, `BalAcc 0.67`) versus `5/6` for the class-weighted PyTorch MLP (`AUC 0.850`, `BalAcc 0.89`).
- **Limitations:** Small minority-class holdout count (`6` healthy biopsies; `3` paired patients in exploratory `GSE23586`) and iterative pipeline refinement after inspecting initial holdout behavior.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="02-host-transcriptomics-dge/results/volcano_plot_GSE10334.png" alt="Patient-Blocked Gingival DGE Volcano Plot" width="100%"/><br/>
      <sub><b>Patient-Blocked DGE:</b> Within-patient periodontitis transcriptional shifts in GSE10334</sub>
    </td>
    <td align="center" width="50%">
      <img src="02-host-transcriptomics-dge/results/roc_comparison_GSE16134.png" alt="Host Transcriptomics Holdout ROC" width="100%"/><br/>
      <sub><b>Unseen-Patient Holdout:</b> Patient-isolated GSE16134 ROC with clustered 95% CIs (n = 66)</sub>
    </td>
  </tr>
</table>

---

## Repository Structure

| Path | Role |
| :--- | :--- |
| [`01-oral-microbiome-ml/`](01-oral-microbiome-ml/) | Salivary 16S compositional ecology, confounder-adjusted DA, and cross-run ML transfer (`PRJNA774299`) |
| [`02-host-transcriptomics-dge/`](02-host-transcriptomics-dge/) | Cross-cohort patient deduplication, patient-blocked DGE, and grouped-CV biomarker modeling (`GSE10334`, `GSE16134`, `GSE23586`) |
| [`DECISIONS.md`](DECISIONS.md) | Audit log of QC exclusions, statistical design choices, negative results, and scope boundaries |
| [`requirements.txt`](requirements.txt) | Cross-platform Python dependencies (`Python 3.10+`) |

## Quick Start

Tested on **Python 3.10+**. Project 1 downloads ~2 MB (~1 min); Project 2 downloads ~150 MB from NCBI GEO (~1–2 min).

```bash
git clone [https://github.com/waelba123/oral-multiomics-compbio.git](https://github.com/waelba123/oral-multiomics-compbio.git)
cd oral-multiomics-compbio
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python 01-oral-microbiome-ml/run_pipeline.py
python 02-host-transcriptomics-dge/run_pipeline.py
```

## Authorship & License

Independently designed, audited, and documented by waelba123 ([`CITATION.cff`](CITATION.cff)) under the [MIT License](LICENSE). All analyzed datasets are publicly archived under NCBI BioProject `PRJNA774299` and NCBI GEO (`GSE10334`, `GSE16134`, `GSE23586`).