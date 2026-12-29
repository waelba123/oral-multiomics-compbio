"""Centralized configuration, paths, logging, and compositional transforms for Project 1."""

import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_DIR / "results"

for _d in (RAW_DIR, PROC_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://raw.githubusercontent.com/martinruhle/Periodontitis_analysis/HEAD/Data"
RAW_FILES = {
    "feature_table": "feature-table.tsv",
    "taxonomy": "taxonomy.tsv",
    "metadata": "metadata_groups.tsv",
}

# Reproducibility & QC parameters
SEED = 42
MIN_READ_DEPTH = 10000
MIN_PREVALENCE = 0.10          # Keep genera present in >=10% of training samples
CLR_PSEUDOCOUNT = 0.5          # Primary pseudocount (sensitivity checked at 0.1 and 1.0)
SENSITIVITY_PSEUDOCOUNTS = (0.1, 0.5, 1.0)

# Statistical & ML parameters
N_PERMANOVA_PERMS = 999
N_CV_FOLDS = 5
N_PERMUTATIONS = 100
N_BOOTSTRAP = 1000
AE_LATENT_DIM = 16
AE_EPOCHS = 120
AE_LR = 1e-3


def setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(RESULTS_DIR / "pipeline.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def clr_transform(counts: np.ndarray, pseudocount: float = CLR_PSEUDOCOUNT) -> np.ndarray:
    """Centered Log-Ratio (CLR) transform on a (samples x taxa) raw count matrix."""
    x = np.asarray(counts, dtype=np.float64) + pseudocount
    log_x = np.log(x)
    return log_x - log_x.mean(axis=1, keepdims=True)