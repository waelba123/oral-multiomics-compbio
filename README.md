# Oral Multi-Omics Computational Biology

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2CA02C?style=flat-square)

**Two complementary computational analyses of oral microbiome and gingival transcriptomics in periodontitis.**

Reproducible pipelines across separate public cohorts—**salivary 16S rRNA microbiome composition** (`PRJNA774299`) and **host gingival tissue transcriptomics** (`GSE10334`, `GSE16134`, `GSE23586`)—built with explicit confounder, batch, provenance, and patient-level isolation audits. *(Because the two modalities come from independent cohorts rather than the same individuals, these are complementary omics analyses rather than paired cross-modal integration.)*

## Key Methodological Lessons

* **Patient-level separation is essential when multiple biopsies come from one person:** Auditing `GSE16134` against `GSE10334` uncovered 90 shared patients (244 overlapping biopsies) despite zero shared GSM accession IDs; enforcing patient-grouped CV and exact Patient-ID holdout exclusion prevented inflated validation metrics.
* **Sequencing-run effects reduce cross-batch transferability:** In `PRJNA774299`, moving from random 5-fold CV (`AUC 0.859–0.877`) to cross-run transfer (`Run 1 ↔ Run 2`) dropped ROC-AUC by `0.08–0.16` across all models, showing why random CV alone overestimates real-world generalization.
* **Neural networks did not outperform simpler baselines at small sample sizes:** Across both datasets, a PyTorch autoencoder (`n = 122`) matched plain `PCA + LogReg`, and a PyTorch MLP (`90` training patients) showed no decisive edge over LASSO or XGBoost under patient-grouped validation.

## Key Results

* **Salivary Microbiome (`PRJNA774299`, $n = 122$ unique subjects):** After removing 6 mocks and 2 low-depth outliers and adjusting for smoking ($p = 0.0158$), sequencing run ($p = 0.013$), and read depth ($p = 0.032$), marginal PERMANOVA detected a periodontitis community difference (marginal $R^2$ = 3.75%, $p = 0.001$; `PERMDISP` $p = 0.016$, so results should be interpreted alongside changes in within-group heterogeneity) and 39 relative compositional associations at FDR $< 0.05$ (`34` resolved genera, `5` higher-rank fallbacks; led by *Fretibacterium*, *Treponema*, *Oribacterium*, and *Haemophilus*). In 5-fold CV, microbiome models reach ROC-AUC `0.859–0.877` vs. `0.576` for a smoking-only baseline, with a PyTorch autoencoder (`0.877`) offering no meaningful gain over plain `PCA + LogReg` (`0.859`). Cross-run transfer (`Run 1 ↔ Run 2`) drops AUC to `0.712–0.787`, reflecting real sequencing-run batch effects; the main limitation is that all samples come from a single center without an external cohort.
* **Host Gingival Transcriptomics (`GSE10334`, 247 biopsies / 90 patients):** Patient-blocked differential expression recovers B-cell/plasma-cell infiltration and epithelial barrier loss, and 5-fold patient-grouped CV yields ROC-AUC `0.907–0.921` across LASSO, XGBoost, and a PyTorch MLP (final LASSO selects 23 genes). Excluding all 90 training patients from `GSE16134` leaves 30 unseen patients (`n = 66`: 6 healthy, 60 diseased), where holdout ROC-AUC ranges from `0.850` to `0.994` with wide patient-clustered 95% CIs and frequent default-threshold healthy misses (`1/6` for XGBoost, `2/6` for LASSO, `5/6` for PyTorch MLP). The main limitations are small validation sample sizes (6 healthy holdout biopsies; 3 paired patients in `GSE23586`) and iterative refinement after inspecting initial holdout results.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="01-oral-microbiome-ml/results/roc_cv_and_crossrun.png" alt="Microbiome CV vs Cross-Run ROC" width="100%"/><br/>
      <sub><b>Project 1:</b> Salivary microbiome 5-fold CV vs. Cross-Run transfer (n = 122)</sub>
    </td>
    <td align="center" width="50%">
      <img src="02-host-transcriptomics-dge/results/roc_comparison_GSE16134.png" alt="Host Transcriptomics Holdout ROC" width="100%"/><br/>
      <sub><b>Project 2:</b> Patient-isolated gingival holdout ROC with cluster 95% CIs (n = 66)</sub>
    </td>
  </tr>
</table>

## Projects

| Project | Question | Methods | Status |
| :--- | :--- | :--- | :---: |
| [`01-oral-microbiome-ml`](01-oral-microbiome-ml/) | How well does the salivary 16S microbiome separate periodontitis beyond smoking and across sequencing runs? | CLR + pseudocount sensitivity, marginal PERMANOVA, confounder-adjusted OLS DA, 5-fold CV & Cross-Run transfer, PCA, LASSO, XGBoost, PyTorch AE ablation | **Complete** |
| [`02-host-transcriptomics-dge`](02-host-transcriptomics-dge/) | Which gingival gene-expression signatures separate periodontitis from healthy tissue across unseen patients? | Patient-blocked OLS DGE, array-background Enrichr, `StratifiedGroupKFold`, patient-clustered bootstrap, LASSO, XGBoost, PyTorch MLP | **Complete** |

## Quick Start

Tested on **Python 3.15.3** (`requirements.txt` pins `numpy==2.6.0`, which requires Python 3.12+). Project 1 downloads ~2 MB (~1 min); Project 2 downloads ~150 MB from NCBI GEO (~1–2 min).

```bash
git clone https://github.com/waelba123/oral-multiomics-compbio.git
cd oral-multiomics-compbio
pip install -r requirements.txt

python 01-oral-microbiome-ml/run_pipeline.py
python 02-host-transcriptomics-dge/run_pipeline.py
```

## License

Released under the [MIT License](LICENSE). Citation metadata is available in [`CITATION.cff`](CITATION.cff).