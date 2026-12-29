"""
Leakage-Free 3-Tier ML & PyTorch Benchmark for Periodontitis Biomarker Discovery.

Inputs:
    - data/processed/GSE10334_expression.csv & metadata (Discovery, n=247)
    - data/processed/GSE16134_expression.csv & metadata (Same-center holdout, pre-dedup n=310)
    - data/processed/GSE23586_expression.csv & metadata (Independent cross-lab test, n=6)

Outputs:
    - results/metrics_summary.json
    - results/biomarker_panel_genes.csv
    - results/roc_comparison_GSE16134.png
    - results/lasso_biomarker_panel.png
    - results/pipeline.log
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from config import (
    DUP_CORR_THRESH,
    MLP_BATCH_SIZE,
    MLP_EPOCHS,
    MLP_LR,
    MLP_WEIGHT_DECAY,
    N_CV_FOLDS,
    N_PERMUTATIONS,
    PROC_DIR,
    RESULTS_DIR,
    SEED,
    TOP_N_GENES,
    max_cross_cohort_correlation,
    setup_logger,
)

logger = setup_logger("biomarker_panel")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GeneExpressionMLP(nn.Module):
    """Lightweight PyTorch MLP for tabular transcriptomic classification."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def select_top_genes_welch(X: np.ndarray, y: np.ndarray, top_n: int = TOP_N_GENES) -> np.ndarray:
    """Select top_n gene column indices by Welch's t-test p-value strictly within training data."""
    _, pvals = ttest_ind(X[y == 1], X[y == 0], axis=0, equal_var=False, nan_policy="omit")
    pvals = np.where(np.isnan(pvals), 1.0, pvals)
    return np.argsort(pvals)[:top_n]


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_arrays: List[np.ndarray],
    epochs: int = MLP_EPOCHS,
    lr: float = MLP_LR,
    batch_size: int = MLP_BATCH_SIZE,
    seed: int = SEED,
) -> Tuple[GeneExpressionMLP, List[np.ndarray]]:
    """Train a class-weighted PyTorch MLP and return predicted probabilities on eval_arrays."""
    set_seed(seed)
    model = GeneExpressionMLP(X_train.shape[1]).to(DEVICE)

    n_pos = float((y_train == 1).sum())
    n_neg = float((y_train == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=MLP_WEIGHT_DECAY)

    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            if len(xb) < 2:  # BatchNorm1d requires >= 2 samples
                continue
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    probs_list: List[np.ndarray] = []
    with torch.no_grad():
        for X_eval in eval_arrays:
            logits = model(torch.tensor(X_eval, dtype=torch.float32, device=DEVICE))
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
    return model, probs_list


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Compute ROC-AUC, accuracy, and F1 score from predicted probabilities."""
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds)),
    }


def load_and_audit_data() -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, float]
]:
    """Load all 3 cohorts and strip hidden GSE10334 duplicates from GSE16134 via full-transcriptome correlation."""
    X_tr_df = pd.read_csv(PROC_DIR / "GSE10334_expression.csv", index_col=0)
    m_tr = pd.read_csv(PROC_DIR / "GSE10334_metadata.csv")
    X_tr_df = X_tr_df.loc[m_tr["sample_id"]]

    X_ho_df = pd.read_csv(PROC_DIR / "GSE16134_expression.csv", index_col=0)
    m_ho = pd.read_csv(PROC_DIR / "GSE16134_metadata.csv")
    X_ho_df = X_ho_df.loc[m_ho["sample_id"]]

    X_ind_df = pd.read_csv(PROC_DIR / "GSE23586_expression.csv", index_col=0)
    m_ind = pd.read_csv(PROC_DIR / "GSE23586_metadata.csv")
    X_ind_df = X_ind_df.loc[m_ind["sample_id"]]

    # Align columns identically across all 3 cohorts
    all_genes = X_tr_df.columns.tolist()
    X_ho_df = X_ho_df[all_genes]
    X_ind_df = X_ind_df[all_genes]

    # Full-transcriptome pairwise correlation audit
    max_corr_ho = max_cross_cohort_correlation(X_tr_df.values, X_ho_df.values)
    keep_mask = max_corr_ho < DUP_CORR_THRESH
    max_corr_ind = float(max_cross_cohort_correlation(X_tr_df.values, X_ind_df.values).max())

    audit = {
        "gse16134_original_n": int(len(m_ho)),
        "duplicates_removed": int((~keep_mask).sum()),
        "gse16134_unseen_n": int(keep_mask.sum()),
        "gse16134_unseen_healthy": int((m_ho.loc[keep_mask, "label"] == 0).sum()),
        "gse16134_unseen_disease": int((m_ho.loc[keep_mask, "label"] == 1).sum()),
        "gse16134_max_r_before": float(max_corr_ho.max()),
        "gse16134_max_r_after": float(max_corr_ho[keep_mask].max()),
        "gse23586_n": int(len(m_ind)),
        "gse23586_max_r_vs_train": max_corr_ind,
    }

    m_ho_clean = m_ho.loc[keep_mask].reset_index(drop=True)
    X_ho_clean = X_ho_df.loc[m_ho_clean["sample_id"]]

    return (
        X_tr_df.values,
        m_tr["label"].values,
        X_ho_clean.values,
        m_ho_clean["label"].values,
        X_ind_df.values,
        m_ind["label"].values,
        all_genes,
        audit,
    )


def run_benchmark(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ho: np.ndarray,
    y_ho: np.ndarray,
    X_ind: np.ndarray,
    y_ind: np.ndarray,
    all_genes: List[str],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], pd.DataFrame, Dict[str, float]]:
    """Run leak-free inside-fold 5-fold CV on GSE10334 and evaluate on GSE16134 + GSE23586."""
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    cv_scores: Dict[str, List[float]] = {"LASSO (L1)": [], "XGBoost": [], "PyTorch MLP": []}

    logger.info(
        f"Running leak-free {N_CV_FOLDS}-fold CV on GSE10334 (inside-fold top-{TOP_N_GENES} DGE, device={DEVICE})..."
    )
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_tr, y_tr), start=1):
        y_f_tr, y_f_va = y_tr[tr_idx], y_tr[val_idx]

        # Feature selection and scaling fit STRICTLY inside each training fold
        top_idx = select_top_genes_welch(X_tr[tr_idx], y_f_tr, TOP_N_GENES)
        scaler = StandardScaler()
        X_f_tr = scaler.fit_transform(X_tr[tr_idx][:, top_idx])
        X_f_va = scaler.transform(X_tr[val_idx][:, top_idx])

        lasso = LogisticRegression(
            l1_ratio=1.0, C=0.25, solver="liblinear", class_weight="balanced", random_state=SEED, max_iter=2000
        )
        lasso.fit(X_f_tr, y_f_tr)
        cv_scores["LASSO (L1)"].append(roc_auc_score(y_f_va, lasso.predict_proba(X_f_va)[:, 1]))

        pos_ratio = (y_f_tr == 0).sum() / max((y_f_tr == 1).sum(), 1)
        xgb = XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_ratio, eval_metric="logloss", random_state=SEED,
        )
        xgb.fit(X_f_tr, y_f_tr)
        cv_scores["XGBoost"].append(roc_auc_score(y_f_va, xgb.predict_proba(X_f_va)[:, 1]))

        _, [mlp_probs] = train_pytorch_mlp(X_f_tr, y_f_tr, [X_f_va], seed=SEED + fold)
        cv_scores["PyTorch MLP"].append(roc_auc_score(y_f_va, mlp_probs))

    # Final models trained on full GSE10334 discovery cohort, tested on unseen GSE16134 + cross-lab GSE23586
    logger.info("Training final models on GSE10334 and evaluating on GSE16134 (unseen) + GSE23586 (cross-lab)...")
    final_top_idx = select_top_genes_welch(X_tr, y_tr, TOP_N_GENES)
    selected_gene_names = [all_genes[i] for i in final_top_idx]

    scaler_tr = StandardScaler()
    X_tr_s = scaler_tr.fit_transform(X_tr[:, final_top_idx])
    X_ho_s = scaler_tr.transform(X_ho[:, final_top_idx])
    # Per-cohort z-scoring on GSE23586 removes cross-lab microarray batch offset without using labels
    X_ind_s = StandardScaler().fit_transform(X_ind[:, final_top_idx])

    lasso_final = LogisticRegression(
        l1_ratio=1.0, C=0.25, solver="liblinear", class_weight="balanced", random_state=SEED, max_iter=2000
    )
    lasso_final.fit(X_tr_s, y_tr)

    pos_ratio_all = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    xgb_final = XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=pos_ratio_all, eval_metric="logloss", random_state=SEED,
    )
    xgb_final.fit(X_tr_s, y_tr)

    _, [mlp_ho_probs, mlp_ind_probs] = train_pytorch_mlp(X_tr_s, y_tr, [X_ho_s, X_ind_s], seed=SEED)

    ho_probs = {
        "LASSO (L1)": lasso_final.predict_proba(X_ho_s)[:, 1],
        "XGBoost": xgb_final.predict_proba(X_ho_s)[:, 1],
        "PyTorch MLP": mlp_ho_probs,
    }
    ind_probs = {
        "LASSO (L1)": lasso_final.predict_proba(X_ind_s)[:, 1],
        "XGBoost": xgb_final.predict_proba(X_ind_s)[:, 1],
        "PyTorch MLP": mlp_ind_probs,
    }

    summary: Dict[str, Dict[str, float]] = {}
    for name in ["LASSO (L1)", "XGBoost", "PyTorch MLP"]:
        ho_m = evaluate_predictions(y_ho, ho_probs[name])
        ind_m = evaluate_predictions(y_ind, ind_probs[name])
        summary[name] = {
            "cv_roc_auc_mean": float(np.mean(cv_scores[name])),
            "cv_roc_auc_std": float(np.std(cv_scores[name])),
            "holdout_roc_auc": ho_m["roc_auc"],
            "holdout_f1": ho_m["f1"],
            "indep_roc_auc": ind_m["roc_auc"],
            "indep_accuracy": ind_m["accuracy"],
        }

    # Save compact non-zero LASSO biomarker panel
    coefs = lasso_final.coef_[0]
    panel_df = pd.DataFrame({"gene": selected_gene_names, "lasso_weight": coefs})
    panel_df = panel_df[panel_df["lasso_weight"].abs() > 1e-6].copy()
    panel_df["abs_weight"] = panel_df["lasso_weight"].abs()
    panel_df = panel_df.sort_values("abs_weight", ascending=False).drop(columns=["abs_weight"]).reset_index(drop=True)
    panel_df.to_csv(RESULTS_DIR / "biomarker_panel_genes.csv", index=False)

    # 100-iteration label-shuffle permutation null test
    logger.info(f"Running {N_PERMUTATIONS}-iteration label-shuffle permutation check...")
    rng = np.random.default_rng(SEED)
    null_aucs: List[float] = []
    for i in range(N_PERMUTATIONS):
        y_shuf = rng.permutation(y_tr)
        lasso_null = LogisticRegression(
            l1_ratio=1.0, C=0.25, solver="liblinear", class_weight="balanced", random_state=SEED + i, max_iter=2000
        )
        lasso_null.fit(X_tr_s, y_shuf)
        null_aucs.append(float(roc_auc_score(y_ho, lasso_null.predict_proba(X_ho_s)[:, 1])))

    null_stats = {"mean_auc": float(np.mean(null_aucs)), "std_auc": float(np.std(null_aucs))}
    return summary, ho_probs, panel_df, null_stats


def plot_roc_comparison(y_ho: np.ndarray, ho_probs: Dict[str, np.ndarray], summary: Dict[str, Dict[str, float]]) -> Path:
    """Save ROC curve comparison on the deduplicated unseen GSE16134 holdout."""
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    palette = {"LASSO (L1)": "#1F77B4", "XGBoost": "#2CA02C", "PyTorch MLP": "#D62728"}

    for name, probs in ho_probs.items():
        fpr, tpr, _ = roc_curve(y_ho, probs)
        auc_val = summary[name]["holdout_roc_auc"]
        ax.plot(fpr, tpr, lw=2.2, color=palette[name], label=f"{name} (Holdout AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1.2, label="Random Chance (AUC = 0.500)")
    ax.set_title(
        f"ROC Comparison on Deduplicated Unseen Holdout (GSE16134, n={len(y_ho)})",
        fontsize=11, fontweight="bold", pad=12,
    )
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = RESULTS_DIR / "roc_comparison_GSE16134.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_biomarker_panel(panel_df: pd.DataFrame) -> Path:
    """Save horizontal bar chart of the top LASSO diagnostic biomarker weights."""
    top = panel_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    colors = ["#D62728" if w > 0 else "#1F77B4" for w in top["lasso_weight"]]
    ax.barh(top["gene"], top["lasso_weight"], color=colors, alpha=0.9)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_title(
        f"LASSO Diagnostic Biomarker Panel (Top {len(top)} of {len(panel_df)} Selected Genes)",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.set_xlabel("L1 Logistic Regression Weight (+ Periodontitis | - Healthy)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = RESULTS_DIR / "lasso_biomarker_panel.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def run_verification(
    audit: Dict[str, float],
    summary: Dict[str, Dict[str, float]],
    panel_df: pd.DataFrame,
    null_stats: Dict[str, float],
    roc_path: Path,
    panel_path: Path,
) -> bool:
    """Log and print the 7-gate integrity and performance verification report."""
    lines = [
        "",
        "=" * 76,
        "             3-TIER ML BENCHMARK & LEAKAGE VERIFICATION REPORT",
        "=" * 76,
    ]
    all_passed = True

    def check(name: str, condition: bool, detail: str) -> None:
        nonlocal all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        lines.append(f"[{status}] {name:<28} | {detail}")

    min_ho_auc = min(m["holdout_roc_auc"] for m in summary.values())
    min_ind_auc = min(m["indep_roc_auc"] for m in summary.values())
    null_mean, null_std = null_stats["mean_auc"], null_stats["std_auc"]

    check(
        "GSE16134 deduplication",
        audit["gse16134_max_r_after"] < DUP_CORR_THRESH and audit["gse16134_unseen_n"] >= 50,
        f"Removed {audit['duplicates_removed']}/{audit['gse16134_original_n']} dupes | Kept n={audit['gse16134_unseen_n']} "
        f"(H={audit['gse16134_unseen_healthy']}, P={audit['gse16134_unseen_disease']}) | Max r: {audit['gse16134_max_r_before']:.4f}->{audit['gse16134_max_r_after']:.4f}",
    )
    check(
        "GSE23586 independence",
        audit["gse23586_max_r_vs_train"] < DUP_CORR_THRESH,
        f"n={audit['gse23586_n']} (Japan cohort) | Max r vs GSE10334 = {audit['gse23586_max_r_vs_train']:.4f}",
    )
    check(
        f"Label-shuffle null ({N_PERMUTATIONS}x)",
        0.40 <= null_mean <= 0.60,
        f"Mean shuffled AUC = {null_mean:.3f} +/- {null_std:.3f} (expected ~0.50)",
    )
    check("Same-center holdout AUC", min_ho_auc >= 0.80, f"Lowest unseen GSE16134 AUC = {min_ho_auc:.3f}")
    check("Cross-lab external AUC", min_ind_auc >= 0.80, f"Lowest independent GSE23586 AUC = {min_ind_auc:.3f}")
    check("Compact LASSO gene panel", 5 <= len(panel_df) <= 50, f"{len(panel_df)} non-zero biomarker genes selected")
    check("Saved plots", roc_path.exists() and panel_path.exists(), f"{roc_path.name}, {panel_path.name}")

    lines.extend([
        "",
        "--- 3-Tier Model Performance Summary (Leak-Free Inside-Fold CV) ---",
        f"{'Model':<13} | {'CV AUC (n=247)':<17} | {'Unseen Holdout (n=66)':<21} | {'Cross-Lab GSE23586 (n=6)':<24}",
        "-" * 76,
    ])
    for name, m in summary.items():
        cv_str = f"{m['cv_roc_auc_mean']:.3f} +/- {m['cv_roc_auc_std']:.3f}"
        ho_str = f"AUC={m['holdout_roc_auc']:.3f} (F1={m['holdout_f1']:.3f})"
        ind_str = f"AUC={m['indep_roc_auc']:.3f} (Acc={m['indep_accuracy']:.3f})"
        lines.append(f"{name:<13} | {cv_str:<17} | {ho_str:<21} | {ind_str:<24}")

    lines.extend([
        "",
        "Top 8 LASSO Biomarker Genes: " + ", ".join(panel_df["gene"].head(8).tolist()),
        "=" * 76,
        "OVERALL STATUS: " + ("ALL GATES PASSED" if all_passed else "CHECK FAILED GATES"),
        "=" * 76,
    ])
    report = "\n".join(lines)
    logger.info(report)
    return all_passed


if __name__ == "__main__":
    set_seed(SEED)
    X_tr, y_tr, X_ho, y_ho, X_ind, y_ind, all_genes, audit = load_and_audit_data()
    summary, ho_probs, panel_df, null_stats = run_benchmark(X_tr, y_tr, X_ho, y_ho, X_ind, y_ind, all_genes)

    with open(RESULTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "deduplication_audit": audit,
                "models": summary,
                "null_permutation_100x": null_stats,
                "n_lasso_genes": len(panel_df),
                "cv_feature_selection": "inside_fold_welch_ttest",
            },
            f,
            indent=2,
        )

    roc_path = plot_roc_comparison(y_ho, ho_probs, summary)
    panel_path = plot_biomarker_panel(panel_df)
    run_verification(audit, summary, panel_df, null_stats, roc_path, panel_path)