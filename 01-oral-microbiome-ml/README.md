# Compositional Oral Microbiome Analysis & Cross-Run ML Benchmark in Periodontitis

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2CA02C?style=flat-square)

A confounder-adjusted, compositional 16S rRNA analysis and machine-learning benchmark of the human salivary microbiome in periodontitis (`PRJNA774299`, $n = 122$ unique subjects across two Illumina MiSeq runs).

---

## Pipeline Architecture & Confounder Audit

```mermaid
flowchart LR
    A["PRJNA774299 Raw 16S\n(130 samples, 6,096 ASVs)"] --> B["QC & Taxa Aggregation\nRemove 6 mocks + 2 low-depth\n122 subjects × 241 genera"]
    B --> C["Prevalence Filter (≥10%)\n& CLR Transform (pc = 0.5)\n+ Sensitivity (0.1, 1.0)"]
    C --> D["Confounder-Adjusted Stats\nAlpha, Marginal PERMANOVA\n& CLR OLS DA (adj. Smoke/Run/Depth)"]
    C --> E["Leak-Free ML Benchmark\n5-Fold CV & Cross-Run (R1 ↔ R2)\nPCA · LASSO · XGBoost · PyTorch AE"]
```

### Methodological Safeguards
* **QC & Subject Verification:** Excludes 6 mock controls and 2 low-depth outliers (`< 10,000` reads: `1,647` and `3,120`), retaining **`n = 122` unique subjects** (`49` Healthy, `73` Periodontitis; `122` unique `BioSample` IDs, zero repeat visits) collapsed to `241` genera (`113` passing the $\ge 10\%$ prevalence filter).
* **Explicit Confounder Audit:** Both **smoking** (`41/73` Periodontitis vs. `16/49` Healthy, Fisher $p = 0.0158$) and **sequencing depth** (median `69,524` vs. `88,475` reads, Mann–Whitney $p = 0.032$) differ significantly between groups. All inferential models adjust simultaneously for `Smoking`, `Run_number`, and `log10(read_depth)`, and ML benchmarks include a **Smoking-only baseline**.
* **Compositional Rigor & Pseudocount Sensitivity:** Counts are transformed via Centered Log-Ratio (CLR, `pseudocount = 0.5`) rather than analyzed as raw relative abundances. Sensitivity checks at `0.1` and `1.0` yield nearly identical effect sizes (Spearman $\rho = 0.994\text{–}0.997$, Jaccard overlap `0.88` on FDR $< 0.05$ genera).
* **Inside-Fold Preprocessing & Cross-Run Evaluation:** Prevalence filtering, CLR transformation, and `StandardScaler` are fit strictly inside each training split. Alongside 5-fold Stratified CV, models are evaluated via **Cross-Run Batch Transfer** (train on Run 1 → test on Run 2, and vice versa) to measure robustness to sequencing-run batch effects.
* **QC & Subject Verification:** Excludes 6 mock controls and 2 low-depth outliers (`< 10,000` reads: `1,647` and `3,120`), retaining **`n = 122` unique subjects** (`49` Healthy, `73` Periodontitis; `122` unique `BioSample` IDs, zero repeat visits) collapsed to `241` taxa (`190` resolved genera, `51` higher-rank fallbacks; `113` passing the $\ge 10\%$ prevalence filter).

---

## Community & Taxa Inference

* **Alpha Diversity (Shannon):** Higher in periodontitis (median `3.12` vs. `3.01`; confounder-adjusted $\beta = +0.148$, $p = 2.06 \times 10^{-5}$; smoking $p = 0.753$, depth $p = 0.138$), consistent with polymicrobial anaerobic expansion in periodontal disease.
* **Marginal PERMANOVA & PERMDISP (Aitchison Distance, 999 permutations; min attainable $p = 0.001$):**

| Covariate | Marginal $R^2$ ($\text{SS}_{\text{effect}} / \text{SS}_{\text{total}}$) | Pseudo-$F$ | PERMANOVA $p$ | PERMDISP $p$ (Dispersion) |
| :--- | :---: | :---: | :---: | :---: |
| **Periodontitis** | `0.0375` | `4.95` | `0.001` | `0.016` (`15.52` vs. `16.51`) |
| **Smoking** | `0.0248` | `3.28` | `0.001` | `0.759` (`16.20` vs. `16.31`) |
| **Run Number (Batch)** | `0.0123` | `1.62` | `0.013` | `0.001` (`15.45` vs. `17.00`) |
| **log10(Read Depth)** | `0.0119` | `1.58` | `0.028` | — |

> **Dispersion note:** PERMANOVA detected differences in community composition across periodontitis ($p = 0.001$) and sequencing run ($p = 0.013$). Because `PERMDISP` is also significant for both ($p = 0.016$ and $p = 0.001$), these results should be interpreted alongside changes in within-group heterogeneity rather than as pure centroid shifts. Smoking shows a compositional shift without a significant dispersion difference ($p = 0.759$).

* **Confounder-Adjusted Relative Compositional Associations (BH-FDR $< 0.05$):** **39 taxa** (`34` resolved genera, `5` higher-rank fallbacks) show significant *relative* CLR shifts after adjusting for smoking, run, and depth (not absolute microbial load). Top periodontitis-enriched genera include `Fretibacterium` ($\beta = +1.63$, $r_{\text{PPD}} = +0.54$), `Treponema` ($\beta = +0.92$, $r_{\text{PPD}} = +0.55$), `Clostridia_vadinBB60_group` ($\beta = +1.61$), and `Phocaeicola` ($\beta = +1.37$), alongside the higher-rank fallback `Veillonellaceae` ($\beta = +1.43$). Top health-associated commensal genera include `Oribacterium` ($\beta = -1.04$, $r_{\text{PPD}} = -0.58$), `Haemophilus` ($\beta = -0.89$, $r_{\text{PPD}} = -0.47$), and `Rothia` ($\beta = -0.78$, $r_{\text{PPD}} = -0.43$).
---

## ML & Autoencoder Ablation Benchmark

All models were evaluated with 1,000× bootstrap 95% CIs on out-of-fold predictions (`n = 122`). A 100× inside-loop label-shuffle sanity check (`Run 1 → Run 2`) yielded mean AUC = **`0.482 ± 0.173`**.

### Tier 1: 5-Fold Stratified CV (Out-of-Fold, $n = 122$)

| Model | OOF AUC [95% CI] | Healthy / Perio Hits (t=0.5) | BalAcc / Macro-F1 / MCC |
| :--- | :---: | :---: | :---: |
| **Smoking Baseline** | `0.576 [0.47, 0.68]` | `33/49` / `41/73` | `0.62 / 0.60 / 0.23` |
| **PCA + LogReg** | `0.859 [0.79, 0.92]` | `37/49` / `59/73` | `0.78 / 0.78 / 0.56` |
| **LASSO (L1)** | `0.870 [0.80, 0.93]` | `43/49` / `51/73` | `0.79 / 0.77 / 0.57` |
| **XGBoost** | `0.859 [0.79, 0.92]` | `39/49` / `60/73` | `0.81 / 0.81 / 0.61` |
| **PyTorch AE + LogReg** | `0.877 [0.81, 0.93]` | `37/49` / `59/73` | `0.78 / 0.78 / 0.56` |

### Tier 2: Cross-Run Batch Transfer (`Run 1 ↔ Run 2`, $n = 122$)

| Model | X-Run AUC [95% CI] | Healthy / Perio Hits (t=0.5) | BalAcc / Macro-F1 / MCC |
| :--- | :---: | :---: | :---: |
| **Smoking Baseline** | `0.428 [0.33, 0.53]` | `15/49` / `32/73` | `0.37 / 0.37 / -0.25` |
| **PCA + LogReg** | `0.782 [0.69, 0.85]` | `36/49` / `47/73` | `0.69 / 0.68 / 0.37` |
| **LASSO (L1)** | `0.712 [0.62, 0.80]` | `36/49` / `41/73` | `0.65 / 0.63 / 0.29` |
| **XGBoost** | `0.743 [0.65, 0.82]` | `32/49` / `49/73` | `0.66 / 0.66 / 0.32` |
| **PyTorch AE + LogReg** | `0.787 [0.70, 0.86]` | `35/49` / `48/73` | `0.69 / 0.68 / 0.36` |

> **Takeaway:**
> 1. **Signal beyond smoking:** Every microbiome model outperforms the smoking-only baseline by ~0.28–0.30 AUC in CV (`0.859–0.877` vs. `0.576`).
> 2. **Nonlinear autoencoder ablation does not beat linear PCA:** Across both CV (`0.877` vs. `0.859`, identical `0.78` BalAcc / `0.56` MCC) and cross-run transfer (`0.787` vs. `0.782`, identical `0.69` BalAcc), the PyTorch autoencoder matches plain `PCA + LogReg` with heavily overlapping CIs—confirming that a neural latent space adds no meaningful advantage at `n = 122`.
> 3. **Real sequencing-run batch drop:** Moving from random CV to cross-run transfer lowers AUC by `0.08–0.16` across all models, matching the significant `Run_number` PERMANOVA effect ($p = 0.013$). Fit on the full cohort, LASSO selects a **24-genus panel** (top weighted taxa: `Oribacterium`, `Rothia`, `Clostridia_vadinBB60_group`, `[Eubacterium]_brachy_group`, `Alloscardovia`).

---

## Limitations

* **Single-Center Cohort ($n = 122$):** All samples come from one clinical center (Oporto, Portugal / `PRJNA774299`). Cross-run validation tests technical batch transfer between two MiSeq runs, not true cross-geography or cross-lab generalization; validating on an independent external 16S cohort is the logical next step.
* **Saliva vs. Subgingival Plaque:** Saliva reflects an integrated oral community rather than site-specific subgingival pocket biofilms, which likely attenuates effect sizes for classic subgingival anaerobes.
* **Genus-Level Aggregation:** Collapsing `6,096` ASVs to `241` genera reduces sparsity and improves cross-run stability, but masks strain- or species-level differences within genera such as *Prevotella* and *Streptococcus*.

---

## Results Gallery

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/aitchison_pca.png" alt="Aitchison PCA" width="100%"/><br/>
      <sub><b>A.</b> Aitchison PCA ordination with marginal PERMANOVA (n = 122)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/differential_abundance.png" alt="Differential Abundance" width="100%"/><br/>
      <sub><b>B.</b> Confounder-adjusted differentially abundant genera (FDR < 0.05)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/roc_cv_and_crossrun.png" alt="ROC CV and Cross-Run" width="100%"/><br/>
      <sub><b>C.</b> 5-fold CV vs. Cross-Run (Run 1 ↔ Run 2) ROC comparison</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/lasso_taxa_panel.png" alt="LASSO Taxa Panel" width="100%"/><br/>
      <sub><b>D.</b> Top weighted genera in the 24-genus LASSO panel</sub>
    </td>
  </tr>
</table>

---

## Reproducibility

Tested on **Python 3.15.3** with pinned versions in `../requirements.txt`. Downloads ~2 MB from `PRJNA774299` and runs in ~30–60 seconds.

```bash
cd 01-oral-microbiome-ml
pip install -r ../requirements.txt
python run_pipeline.py
```

<details>
<summary><b>Project Structure & Integrity Gates (Click to expand)</b></summary>

```text
01-oral-microbiome-ml/
├── run_pipeline.py                  # Single-command reproducible pipeline runner
├── src/
│   ├── config.py                    # Centralized QC, CLR, and model hyperparameters
│   ├── fetch_microbiome.py          # PRJNA774299 download, mock/depth QC, genus aggregation
│   ├── compositional_stats.py       # Alpha diversity, marginal PERMANOVA, CLR DA, pseudocount audit
│   └── microbiome_ml.py             # Leak-free 5-fold CV, Cross-Run transfer, PyTorch AE ablation
└── results/
    ├── compositional_stats_summary.json
    ├── differential_abundance.csv
    ├── ml_metrics_summary.json
    ├── lasso_taxa_panel.csv
    └── *.png                        # High-DPI publication figures
```

**All 4 Pipeline Integrity Gates Passed:**
1. **CV subject isolation:** `0` shared `BioSample` IDs across 5-fold CV train/val splits.
2. **Cross-run subject isolation:** `0` shared `BioSample` IDs between Run 1 and Run 2.
3. **Inside-loop label-shuffle sanity (`100×`):** Mean shuffled AUC = `0.482 ± 0.173`.
4. **Saved output artifacts:** All figures and result tables verified on disk.

</details>

---

## AI-Assisted Development Disclosure

* **Scope of AI Use:** Large Language Models (LLMs) were used as an interactive coding and documentation assistant to accelerate Python/PyTorch scaffolding, visualization code, and README formatting.
* **Human Ownership & Verification:** All research questions, clinical/ecological interpretations, confounder adjustments, and validation decisions are owned by the author. Every script was executed locally on `PRJNA774299` and audited against sequencing-depth, smoking, pseudocount-sensitivity, and cross-run batch checks.