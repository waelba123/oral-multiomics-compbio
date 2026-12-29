# Oral Multi-Omics Computational Biology Portfolio

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2CA02C?style=flat-square)

Reproducible computational biology pipelines investigating host–microbiome molecular signatures in human periodontal disease, built with strict patient-level validation, leakage auditing, and transparent statistical reporting.

## Projects

| Project | Focus | Key Methods | Status |
| :--- | :--- | :--- | :---: |
| [`02-host-transcriptomics-dge`](02-host-transcriptomics-dge/) | Human gingival tissue transcriptomics (`GSE10334`, `GSE16134`, `GSE23586`) | Patient-blocked OLS DGE, background-controlled enrichment, `StratifiedGroupKFold`, LASSO, XGBoost, PyTorch MLP | **Complete** |
| `01-oral-microbiome-ml` | Oral microbiome compositional analysis & representation learning | CLR transformation, alpha/beta diversity, SHAP taxa importance, PyTorch Autoencoder | *In Progress* |

## Environment

Pinned dependencies tested on **Python 3.15.3** are recorded in [`requirements.txt`](requirements.txt).

## License

Released under the [MIT License](LICENSE).