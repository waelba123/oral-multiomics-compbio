"""Central configuration and logging utilities for Project 2 (Host Transcriptomics)."""

import logging
from pathlib import Path
import numpy as np

# Directory layout
BASE_DIR: Path = Path(__file__).resolve().parents[1]
RAW_DIR: Path = BASE_DIR / "data" / "raw"
PROC_DIR: Path = BASE_DIR / "data" / "processed"
RESULTS_DIR: Path = BASE_DIR / "results"

for _dir in (RAW_DIR, PROC_DIR, RESULTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Reproducibility & modeling hyperparameters
SEED: int = 42
TOP_N_GENES: int = 200
DUP_CORR_THRESH: float = 0.99
N_CV_FOLDS: int = 5
N_PERMUTATIONS: int = 100

# PyTorch MLP settings
MLP_EPOCHS: int = 60
MLP_LR: float = 1e-3
MLP_BATCH_SIZE: int = 32
MLP_WEIGHT_DECAY: float = 1e-2


def setup_logger(name: str, log_filename: str = "pipeline.log") -> logging.Logger:
    """Configure a logger that writes timestamped output to both console and results/pipeline.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(RESULTS_DIR / log_filename, mode="a", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger


def max_cross_cohort_correlation(X_ref: np.ndarray, X_query: np.ndarray) -> np.ndarray:
    """Compute max Pearson correlation of each query sample against all reference samples."""
    A = (X_ref - X_ref.mean(axis=1, keepdims=True)) / (X_ref.std(axis=1, keepdims=True) + 1e-8)
    B = (X_query - X_query.mean(axis=1, keepdims=True)) / (X_query.std(axis=1, keepdims=True) + 1e-8)
    corr_matrix = (A @ B.T) / A.shape[1]
    return corr_matrix.max(axis=0)