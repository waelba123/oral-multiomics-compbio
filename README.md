# Oral Multi-Omics Computational Biology

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2CA02C?style=flat-square)

Gene expression analysis of gingival tissue in periodontitis, with patient-grouped validation. A microbiome analysis is planned.

## Key Results

Across 247 gingival biopsies from 90 patients (`GSE10334`), patient-blocked differential expression recovers hallmark B-cell/plasma-cell infiltration and epithelial barrier loss, and 5-fold patient-grouped cross-validation yields ROC-AUC `0.907–0.921` across LASSO, XGBoost, and a PyTorch MLP. Fit on the full discovery cohort, LASSO selects a 23-gene panel. Excluding all 90 training patients from `GSE16134` leaves 30 unseen patients (`n = 66`: 6 healthy, 60 diseased), where holdout ROC-AUC ranges from `0.850` to `0.994` with wide patient-clustered 95% CIs and substantial default-threshold healthy misses (`1/6` healthy correct for XGBoost, `2/6` for LASSO, `5/6` for PyTorch MLP). The main limitations are small validation sample sizes (6 healthy holdout biopsies in `GSE16134`; 3 paired patients in `GSE23586`) and iterative refinement of the pipeline after inspecting initial holdout results, so model rankings are not statistically decisive and validation on a new independent cohort is the logical next step.

<p align="center">
  <img src="02-host-transcriptomics-dge/results/roc_comparison_GSE16134.png" alt="Patient-isolated holdout ROC comparison" width="70%"/>
</p>

## Projects

| Project | Question | Methods | Status |
| :--- | :--- | :--- | :---: |
| [`02-host-transcriptomics-dge`](02-host-transcriptomics-dge/) | Which gingival gene-expression signatures separate periodontitis from healthy tissue across unseen patients? | Patient-blocked OLS DGE, array-background Enrichr, `StratifiedGroupKFold`, patient-clustered bootstrap, LASSO, XGBoost, PyTorch MLP | **Complete** |

**Planned:** `01-oral-microbiome-ml` — compositional oral microbiome analysis (CLR transformation, diversity metrics, SHAP taxa importance, and a PyTorch autoencoder).

## Quick Start

Tested on **Python 3.15.3** (`requirements.txt` pins `numpy==2.6.0`, which requires Python 3.12+). Running the pipeline downloads ~150 MB of NCBI GEO data and takes ~1–2 minutes.

```bash
git clone https://github.com/waelba123/oral-multiomics-compbio.git
cd oral-multiomics-compbio
pip install -r requirements.txt
python 02-host-transcriptomics-dge/run_pipeline.py
```

## License

Released under the [MIT License](LICENSE). Citation metadata is available in [`CITATION.cff`](CITATION.cff).