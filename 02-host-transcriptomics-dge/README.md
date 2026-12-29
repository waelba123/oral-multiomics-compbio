# Host Gingival Transcriptomics & Biomarker Discovery in Periodontitis

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Tabular_ML-189FDD?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LASSO_L1-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Data](https://img.shields.io/badge/Data-NCBI_GEO_(GPL570)-2CA02C?style=flat-square)

An end-to-end, leakage-audited computational biology pipeline for differential gene expression (DGE), pathway enrichment, and diagnostic biomarker discovery in human periodontitis gingival tissue across a **3-tier cross-cohort validation design** (`GSE10334`, `GSE16134`, `GSE23586`).

---

## Pipeline Architecture & Leakage Audit

~~~mermaid
flowchart LR
    A["NCBI GEO Raw Data\nGPL570 (~20k genes)"] --> B["GSE10334 Discovery\n(n = 247)"]
    A --> C["GSE16134 Holdout\n(n = 310 raw)"]
    A --> D["GSE23586 Japan Lab\n(n = 6, max r = 0.889)"]
    B --> E["Inside-Fold Welch DGE\n& Pathway Enrichment"]
    C --> F["Correlation Audit\nStrip 244 dupes (r >= 0.99)\nKeep n = 66 unseen"]
    E --> G["LASSO · XGBoost · PyTorch MLP\n+ 100x Label-Shuffle Null"]
    F --> G
    D --> G
~~~

### Key Findings
* **Hallmark Disease Biology:** Unsupervised DGE on `GSE10334` (Welch's t-test, BH-FDR < 0.05, |log2FC| ≥ 1.0) recovered **B-cell/plasma cell infiltration** (`MZB1` +2.23, `IGHM` +2.24, `TNFRSF17` +2.17, `CD79A` +1.80), **chemotaxis & matrix degradation** (`CXCL6` +1.94, `CXCL1` +1.79, `MMP7` +1.49, `MMP12` +1.34), and **epithelial barrier loss** (`DSC1` −2.10, `FLG2` −1.61, `KRT2` −1.53, `LOR` −1.37).
* **Hidden Cross-Study Duplication Catch:** Full-transcriptome pairwise correlation auditing exposed **244 hidden duplicate biopsies** between `GSE10334` and `GSE16134` ($r > 0.995$, max $r = 0.9988$) despite zero shared GSM accession IDs. Stripping all samples with $r \ge 0.99$ isolated **66 genuinely unseen holdout samples** (max $r = 0.9887$) and removed inflated neural network test scores.
* **Zero Leakage Confirmed:** Inside-fold feature selection/scaling and a 100-iteration label-shuffle permutation test (mean null AUC = **0.447 ± 0.181**) verify an honest generalization benchmark.

---

## 3-Tier Model Benchmark

All models were trained strictly on `GSE10334` using inside-fold Welch's t-test selection (top 200 genes) and training-only `StandardScaler` fitting.

| Model | 5-Fold CV AUC (`GSE10334`, n=247) | Deduplicated Holdout (`GSE16134`, n=66) | Independent Cross-Lab (`GSE23586`, n=6) |
| :--- | :---: | :---: | :---: |
| **LASSO (L1, 21 genes)** | `0.927 ± 0.037` | **AUC = 0.922** (F1 = 0.968) | **AUC = 0.889** (Acc = 0.667) |
| **XGBoost** | `0.915 ± 0.057` | **AUC = 0.944** (F1 = 0.960) | **AUC = 0.889** (Acc = 0.833) |
| **PyTorch MLP** | `0.927 ± 0.037` | **AUC = 0.861** (F1 = 0.959) | **AUC = 1.000** (Acc = 1.000) |

> **Takeaway:** In the small-N, high-dimensional omics regime, classical regularized and tree-based models (`XGBoost` 0.944, `LASSO` 0.922) outperformed the PyTorch MLP (`0.861`) on the deduplicated holdout, while LASSO compressed ~20,000 genes into a compact **21-gene diagnostic panel** (top weighted markers: `IREB2`, `HSH2D`, `AHNAK2`, `COQ2`, `VWF`, `DCAF13`, `BTG2`, `FAM57A`).

---

## Results Gallery

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/volcano_plot_GSE10334.png" alt="Volcano Plot" width="100%"/><br/>
      <sub><b>A.</b> Differential expression on discovery cohort (GSE10334)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/pathway_enrichment_GSE10334.png" alt="Pathway Enrichment" width="100%"/><br/>
      <sub><b>B.</b> Enriched biological pathways (upregulated DEGs)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/roc_comparison_GSE16134.png" alt="ROC Comparison" width="100%"/><br/>
      <sub><b>C.</b> ROC comparison on deduplicated holdout (GSE16134, n=66)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/lasso_biomarker_panel.png" alt="LASSO Biomarker Panel" width="100%"/><br/>
      <sub><b>D.</b> Top weighted genes in the 21-gene LASSO panel</sub>
    </td>
  </tr>
</table>

---

## Reproducibility

~~~bash
cd 02-host-transcriptomics-dge
pip install -r ../requirements.txt
python run_pipeline.py
~~~

<details>
<summary><b>Project Structure & Automated Verification Gates (Click to expand)</b></summary>

~~~text
02-host-transcriptomics-dge/
├── run_pipeline.py            # Single-command reproducible pipeline runner
├── src/
│   ├── config.py              # Centralized hyperparameters, paths, logging, and correlation audit
│   ├── fetch_geo.py           # Automated NCBI GEO download, probe-to-gene mapping, and alignment
│   ├── dge_enrichment.py      # Welch's t-test, BH-FDR correction, volcano & pathway enrichment
│   └── biomarker_panel.py     # Leak-free inside-fold CV, LASSO / XGBoost / PyTorch MLP, 100x null test
└── results/
    ├── metrics_summary.json   # Full 3-tier metrics + deduplication & permutation audit
    ├── biomarker_panel_genes.csv
    ├── dge_results_GSE10334.csv
    ├── pathway_enrichment_GSE10334.csv
    ├── pipeline.log
    └── *.png                  # High-DPI publication figures
~~~

**All 7 Integrity & Performance Gates Passed:**
1. `GSE16134` deduplication: removed 244/310 duplicates (max $r$: `0.9988 → 0.9887`), kept `n = 66` unseen biopsies.
2. `GSE23586` independence: verified cross-lab Japanese cohort (`n = 6`, max $r = 0.8885$ vs. training).
3. Label-shuffle null (100×): mean shuffled AUC = `0.447 ± 0.181`.
4. Same-center holdout AUC ≥ 0.80 across all 3 models (min = `0.861`).
5. Cross-lab external AUC ≥ 0.80 across all 3 models (min = `0.889`).
6. Compact LASSO gene panel (`21` non-zero genes).
7. Automated figure generation verified on disk.

</details>

---

## Frequently Asked Questions (FAQ)

<details>
<summary><b>Why were 244 samples removed from GSE16134 instead of using all 310?</b></summary>

Although `GSE10334` and `GSE16134` share zero GSM accession IDs, both were generated by the same Columbia University research group on `GPL570`. Full-transcriptome pairwise correlation auditing revealed 244 biopsies in `GSE16134` with $r > 0.995$ (max $r = 0.9988$) to training biopsies in `GSE10334`. Leaving them in inflated the PyTorch MLP external AUC to `0.988`; stripping all samples with $r \ge 0.99$ isolated the `n = 66` genuinely unseen holdout biopsies.
</details>

<details>
<summary><b>Why did XGBoost and LASSO outperform the PyTorch MLP on the unseen holdout?</b></summary>

In small-sample, high-dimensional tabular omics (`n = 247` training samples, ~20,000 genes), regularized linear models (`LASSO`, AUC `0.922`) and shallow gradient-boosted trees (`XGBoost`, AUC `0.944`) generally resist overfitting better than neural networks (`PyTorch MLP`, AUC `0.861`). Benchmarking all three honestly demonstrates both model trade-offs and why deep learning requires careful regularization and leakage auditing on small clinical cohorts.
</details>

<details>
<summary><b>Why include GSE23586 (n = 6) if it is a small cohort?</b></summary>

Even after deduplication, the remaining 66 samples in `GSE16134` come from the same clinical center as the training set. `GSE23586` (Osaka University, Japan) provides a fully independent cross-lab, cross-country test on the same `GPL570` platform (max $r = 0.8885$ vs. training). Per-cohort z-scoring is applied to `GSE23586` to account for inter-lab microarray intensity shifts without using class labels.
</details>

<details>
<summary><b>How is zero data leakage verified?</b></summary>

1. **Inside-fold feature selection & scaling:** Welch's t-test (top 200 genes) and `StandardScaler` are fit strictly inside each CV training fold.
2. **Cross-cohort correlation audit:** Hidden duplicates ($r \ge 0.99$) are automatically detected and removed before evaluation.
3. **100× Label-shuffle permutation test:** Training LASSO on 100 random label permutations yields a mean holdout AUC of `0.447 ± 0.181` (random chance), confirming no hidden target leakage.
</details>

<details>
<summary><b>Why aren't the raw or processed gene expression CSVs uploaded here?</b></summary>

Raw and processed GEO matrices exceed ~150 MB and are excluded via `.gitignore` to keep the repository lightweight. Running `python run_pipeline.py` automatically downloads the cohorts from NCBI GEO, aligns the probe-to-gene mappings, and reproduces all tables, logs, and figures locally.
</details>

---

## AI-Assisted Development Disclosure

* **Scope of AI Use:** Large Language Models (LLMs) were used as an interactive coding and documentation assistant during development to accelerate Python/PyTorch scaffolding, refactoring, plotting code, and README formatting.
* **Human Ownership & Verification:** All research questions, clinical and biological interpretations, experimental design choices, and code acceptance decisions are owned by the author. Every script was executed locally on real NCBI GEO datasets and verified against automated integrity gates—including diagnosing and resolving hidden cross-study sample duplication, enforcing inside-fold CV feature selection, and running 100-iteration permutation null checks—rather than accepting generated code or initial metrics at face value.