"""
Patient-Grouped 3-Tier ML & PyTorch Benchmark for Periodontitis Biomarker Discovery.

Design & Safeguards:
    - Discovery CV: 5-fold StratifiedGroupKFold grouped by patient_id (90 patients, 247 biopsies)
      with inside-fold patient-blocked DGE (top 200 genes) and training-only StandardScaler.
    - Same-Center Holdout (GSE16134): Excludes all 90 GSE10334 patients by exact Patient ID,
      retaining 30 unseen patients (n=66: 6 healthy, 60 diseased), with 1,000x patient-clustered
      bootstrap 95% CIs for ROC-AUC and explicit healthy/diseased hit counts.
    - Cross-Lab Exploratory Test (GSE23586, n=6 from 3 paired patients): Independent Osaka
      University cohort. LIMITATION: Per-cohort z-scoring is transductive (uses the test cohort's
      mean/SD and implicitly assumes a similar class mix); 3 patients (n=6) is exploratory only.
"""

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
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


def select_top_genes_blocked(
    X: np.ndarray, y: np.ndarray, patient_ids: np.ndarray, top_n: int = TOP_N_GENES
) -> np.ndarray:
    """Select top_n genes via patient-blocked fixed-effects OLS strictly within training data."""
    uniq_p, inv = np.unique(patient_ids, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)

    y_sums = np.bincount(inv, weights=y.astype(np.float64))
    y_tilde = y.astype(np.float64) - (y_sums / counts)[inv]

    p_sums = np.zeros((len(uniq_p), X.shape[1]), dtype=np.float64)
    np.add.at(p_sums, inv, X)
    X_tilde = X - (p_sums / counts[:, None])[inv]

    denom = float(np.dot(y_tilde, y_tilde))
    beta = (y_tilde @ X_tilde) / max(denom, 1e-12)
    resid = X_tilde - np.outer(y_tilde, beta)

    dof = max(len(y) - len(uniq_p) - 1, 1)
    s2 = np.sum(resid ** 2, axis=0) / dof
    se = np.sqrt(np.maximum(s2 / max(denom, 1e-12), 1e-12))

    t_stat = np.abs(beta / se)
    pval = 2.0 * stats.t.sf(t_stat, df=dof)
    pval = np.where(np.isnan(pval), 1.0, pval)
    return np.argsort(pval)[:top_n]


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_arrays: List[np.ndarray],
    epochs: int = MLP_EPOCHS,
    lr: float = MLP_LR,
    batch_size: int = MLP_BATCH_SIZE,
    seed: int = SEED,
) -> Tuple[GeneExpressionMLP, List[np.ndarray]]:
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
            if len(xb) < 2:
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


def bootstrap_auc_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> Tuple[float, float]:
    """Patient-clustered 95% bootstrap confidence interval for ROC-AUC."""
    rng = np.random.default_rng(seed)
    uniq_patients = np.unique(patient_ids)
    patient_to_idx = {pid: np.where(patient_ids == pid)[0] for pid in uniq_patients}
    n_patients = len(uniq_patients)

    aucs: List[float] = []
    for _ in range(n_boot):
        sampled_pids = rng.choice(uniq_patients, size=n_patients, replace=True)
        idx = np.concatenate([patient_to_idx[pid] for pid in sampled_pids])
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], probs[idx])))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def evaluate_predictions(
    y_true: np.ndarray, probs: np.ndarray, patient_ids: Optional[np.ndarray] = None
) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    healthy_mask = y_true == 0
    disease_mask = y_true == 1
    out: Dict[str, float] = {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "balanced_acc": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "healthy_correct": int(((preds == 0) & healthy_mask).sum()),
        "healthy_total": int(healthy_mask.sum()),
        "disease_correct": int(((preds == 1) & disease_mask).sum()),
        "disease_total": int(disease_mask.sum()),
    }
    if patient_ids is not None:
        ci_lo, ci_hi = bootstrap_auc_ci(y_true, probs, patient_ids)
        out["auc_ci_low"] = ci_lo
        out["auc_ci_high"] = ci_hi
    return out


def load_and_audit_data():
    """Load all 3 cohorts and isolate GSE16134 unseen holdout by exact Patient ID exclusion."""
    X_tr_df = pd.read_csv(PROC_DIR / "GSE10334_expression.csv", index_col=0)
    m_tr = pd.read_csv(PROC_DIR / "GSE10334_metadata.csv")
    X_tr_df = X_tr_df.loc[m_tr["sample_id"]]

    X_ho_df = pd.read_csv(PROC_DIR / "GSE16134_expression.csv", index_col=0)
    m_ho = pd.read_csv(PROC_DIR / "GSE16134_metadata.csv")
    X_ho_df = X_ho_df.loc[m_ho["sample_id"]]

    X_ind_df = pd.read_csv(PROC_DIR / "GSE23586_expression.csv", index_col=0)
    m_ind = pd.read_csv(PROC_DIR / "GSE23586_metadata.csv")
    X_ind_df = X_ind_df.loc[m_ind["sample_id"]]

    all_genes = X_tr_df.columns.tolist()
    X_ho_df = X_ho_df[all_genes]
    X_ind_df = X_ind_df[all_genes]

    # Primary isolation: exact Patient-ID exclusion
    train_patients = set(m_tr["patient_id"])
    keep_mask = ~m_ho["patient_id"].isin(train_patients)
    m_ho_clean = m_ho.loc[keep_mask].reset_index(drop=True)
    X_ho_clean = X_ho_df.loc[m_ho_clean["sample_id"]]

    shared_patients_after = len(train_patients.intersection(set(m_ho_clean["patient_id"])))

    # Secondary safety check: full-transcriptome pairwise correlation audit
    max_corr_before = float(max_cross_cohort_correlation(X_tr_df.values, X_ho_df.values).max())
    max_corr_after = float(max_cross_cohort_correlation(X_tr_df.values, X_ho_clean.values).max())
    max_corr_ind = float(max_cross_cohort_correlation(X_tr_df.values, X_ind_df.values).max())

    audit = {
        "gse10334_n": int(len(m_tr)),
        "gse10334_patients": int(m_tr["patient_id"].nunique()),
        "gse16134_original_n": int(len(m_ho)),
        "gse16134_removed_n": int((~keep_mask).sum()),
        "gse16134_unseen_n": int(len(m_ho_clean)),
        "gse16134_unseen_patients": int(m_ho_clean["patient_id"].nunique()),
        "gse16134_unseen_healthy": int((m_ho_clean["label"] == 0).sum()),
        "gse16134_unseen_disease": int((m_ho_clean["label"] == 1).sum()),
        "shared_patients_after_filter": shared_patients_after,
        "gse16134_max_r_before": max_corr_before,
        "gse16134_max_r_after": max_corr_after,
        "gse23586_n": int(len(m_ind)),
        "gse23586_patients": int(m_ind["patient_id"].nunique()),
        "gse23586_max_r_vs_train": max_corr_ind,
    }

    return (
        X_tr_df.values,
        m_tr["label"].values,
        m_tr["patient_id"].values,
        X_ho_clean.values,
        m_ho_clean["label"].values,
        m_ho_clean["patient_id"].values,
        X_ind_df.values,
        m_ind["label"].values,
        all_genes,
        audit,
    )


def run_benchmark(X_tr, y_tr, p_tr, X_ho, y_ho, p_ho, X_ind, y_ind, all_genes):
    """Run patient-grouped 5-fold CV and evaluate on unseen GSE16134 + exploratory GSE23586."""
    sgkf = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    cv_scores: Dict[str, List[float]] = {"LASSO (L1)": [], "XGBoost": [], "PyTorch MLP": []}

    logger.info(
        f"Running patient-grouped {N_CV_FOLDS}-fold CV (StratifiedGroupKFold, inside-fold blocked DGE, device={DEVICE})..."
    )
    cv_patient_leakage = 0
    for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X_tr, y_tr, groups=p_tr), start=1):
        cv_patient_leakage += len(set(p_tr[tr_idx]).intersection(set(p_tr[val_idx])))
        y_f_tr, y_f_va = y_tr[tr_idx], y_tr[val_idx]

        top_idx = select_top_genes_blocked(X_tr[tr_idx], y_f_tr, p_tr[tr_idx], TOP_N_GENES)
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

    # Final models on full GSE10334
    logger.info("Training final models on GSE10334 and evaluating on unseen GSE16134 + exploratory GSE23586...")
    final_top_idx = select_top_genes_blocked(X_tr, y_tr, p_tr, TOP_N_GENES)
    selected_gene_names = [all_genes[i] for i in final_top_idx]

    scaler_tr = StandardScaler()
    X_tr_s = scaler_tr.fit_transform(X_tr[:, final_top_idx])
    X_ho_s = scaler_tr.transform(X_ho[:, final_top_idx])

    # Transductive per-cohort z-scoring on GSE23586 to align cross-lab batch offset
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
        ho_m = evaluate_predictions(y_ho, ho_probs[name], patient_ids=p_ho)
        ind_m = evaluate_predictions(y_ind, ind_probs[name], patient_ids=None)
        summary[name] = {
            "cv_roc_auc_mean": float(np.mean(cv_scores[name])),
            "cv_roc_auc_std": float(np.std(cv_scores[name])),
            "holdout_roc_auc": ho_m["roc_auc"],
            "holdout_auc_ci_low": ho_m["auc_ci_low"],
            "holdout_auc_ci_high": ho_m["auc_ci_high"],
            "holdout_balanced_acc": ho_m["balanced_acc"],
            "holdout_macro_f1": ho_m["macro_f1"],
            "holdout_mcc": ho_m["mcc"],
            "holdout_healthy_correct": ho_m["healthy_correct"],
            "holdout_healthy_total": ho_m["healthy_total"],
            "holdout_disease_correct": ho_m["disease_correct"],
            "holdout_disease_total": ho_m["disease_total"],
            "indep_roc_auc": ind_m["roc_auc"],
            "indep_balanced_acc": ind_m["balanced_acc"],
        }

    coefs = lasso_final.coef_[0]
    panel_df = pd.DataFrame({"gene": selected_gene_names, "lasso_weight": coefs})
    panel_df = panel_df[panel_df["lasso_weight"].abs() > 1e-6].copy()
    panel_df["abs_weight"] = panel_df["lasso_weight"].abs()
    panel_df = panel_df.sort_values("abs_weight", ascending=False).drop(columns=["abs_weight"]).reset_index(drop=True)
    panel_df.to_csv(RESULTS_DIR / "biomarker_panel_genes.csv", index=False)

    logger.info(f"Running {N_PERMUTATIONS}-iteration inside-loop label-shuffle sanity check...")
    rng = np.random.default_rng(SEED)
    null_aucs: List[float] = []
    for i in range(N_PERMUTATIONS):
        y_shuf = rng.permutation(y_tr)
        shuf_idx = select_top_genes_blocked(X_tr, y_shuf, p_tr, TOP_N_GENES)
        sc_null = StandardScaler()
        X_tr_null = sc_null.fit_transform(X_tr[:, shuf_idx])
        X_ho_null = sc_null.transform(X_ho[:, shuf_idx])
        lasso_null = LogisticRegression(
            l1_ratio=1.0, C=0.25, solver="liblinear", class_weight="balanced", random_state=SEED + i, max_iter=2000
        )
        lasso_null.fit(X_tr_null, y_shuf)
        null_aucs.append(float(roc_auc_score(y_ho, lasso_null.predict_proba(X_ho_null)[:, 1])))

    null_stats = {"mean_auc": float(np.mean(null_aucs)), "std_auc": float(np.std(null_aucs))}
    return summary, ho_probs, panel_df, null_stats, cv_patient_leakage


def plot_roc_comparison(y_ho: np.ndarray, ho_probs: Dict[str, np.ndarray], summary: Dict[str, Dict[str, float]]) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    palette = {"LASSO (L1)": "#1F77B4", "XGBoost": "#2CA02C", "PyTorch MLP": "#D62728"}

    for name, probs in ho_probs.items():
        fpr, tpr, _ = roc_curve(y_ho, probs)
        m = summary[name]
        ax.plot(
            fpr, tpr, lw=2.2, color=palette[name],
            label=f"{name} (AUC = {m['holdout_roc_auc']:.3f}, 95% cluster CI [{m['holdout_auc_ci_low']:.2f}, {m['holdout_auc_ci_high']:.2f}])",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1.2, label="Random Chance (AUC = 0.500)")
    ax.set_title(
        f"ROC on Patient-Isolated Holdout (GSE16134, n={len(y_ho)}, 30 Unseen Patients)",
        fontsize=10.5, fontweight="bold", pad=12,
    )
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = RESULTS_DIR / "roc_comparison_GSE16134.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_biomarker_panel(panel_df: pd.DataFrame) -> Path:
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


def run_report(audit, summary, panel_df, null_stats, cv_patient_leakage, roc_path, panel_path) -> bool:
    lines = [
        "",
        "=" * 94,
        "                      INTEGRITY GATES & 3-TIER PERFORMANCE REPORT",
        "=" * 94,
        "--- Pipeline Integrity Gates (Data Isolation & Sanity Checks Only) ---",
    ]
    all_passed = True

    def check(name: str, condition: bool, detail: str) -> None:
        nonlocal all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        lines.append(f"[{status}] {name:<30} | {detail}")

    null_mean, null_std = null_stats["mean_auc"], null_stats["std_auc"]

    check("CV patient-group isolation", cv_patient_leakage == 0, f"Shared patients across CV train/val folds = {cv_patient_leakage}")
    check(
        "Holdout Patient-ID isolation",
        audit["shared_patients_after_filter"] == 0,
        f"Removed {audit['gse16134_removed_n']}/{audit['gse16134_original_n']} biopsies | Kept n={audit['gse16134_unseen_n']} "
        f"({audit['gse16134_unseen_patients']} unseen patients: H={audit['gse16134_unseen_healthy']}, P={audit['gse16134_unseen_disease']})",
    )
    check(
        "GSE23586 paired patients",
        audit["gse23586_patients"] == 3,
        f"n={audit['gse23586_n']} biopsies across {audit['gse23586_patients']} paired patients | Max r vs train = {audit['gse23586_max_r_vs_train']:.4f}",
    )
    check(
        "Secondary correlation audit",
        audit["gse16134_max_r_after"] < DUP_CORR_THRESH and audit["gse23586_max_r_vs_train"] < DUP_CORR_THRESH,
        f"GSE16134 max r: {audit['gse16134_max_r_before']:.4f}->{audit['gse16134_max_r_after']:.4f}",
    )
    check(
        f"Label-shuffle sanity ({N_PERMUTATIONS}x)",
        0.35 <= null_mean <= 0.65,
        f"Inside-loop shuffled AUC = {null_mean:.3f} +/- {null_std:.3f} (checks target alignment only)",
    )
    check("Saved output artifacts", roc_path.exists() and panel_path.exists(), f"{roc_path.name}, {panel_path.name}")

    lines.extend([
        "",
        "--- 3-Tier Performance Summary (Patient-Clustered 95% CIs; Reported Neutrally) ---",
        f"{'Model':<12} | {'Grouped CV AUC':<16} | {'Holdout AUC [Cluster CI]':<24} | {'Healthy Hits':<12} | {'BalAcc / MacF1 / MCC'}",
        "-" * 94,
    ])
    for name, m in summary.items():
        cv_s = f"{m['cv_roc_auc_mean']:.3f} +/- {m['cv_roc_auc_std']:.3f}"
        ho_s = f"{m['holdout_roc_auc']:.3f} [{m['holdout_auc_ci_low']:.2f}, {m['holdout_auc_ci_high']:.2f}]"
        hit_s = f"{m['holdout_healthy_correct']}/{m['holdout_healthy_total']} (P:{m['holdout_disease_correct']}/{m['holdout_disease_total']})"
        imb_s = f"{m['holdout_balanced_acc']:.2f} / {m['holdout_macro_f1']:.2f} / {m['holdout_mcc']:.2f}"
        lines.append(f"{name:<12} | {cv_s:<16} | {ho_s:<24} | {hit_s:<12} | {imb_s}")

    lines.extend([
        "",
        f"LASSO Non-Zero Biomarker Panel ({len(panel_df)} genes): " + ", ".join(panel_df["gene"].head(8).tolist()),
        "=" * 94,
        "INTEGRITY STATUS: " + ("ALL INTEGRITY GATES PASSED" if all_passed else "INTEGRITY CHECK FAILED"),
        "=" * 94,
    ])
    logger.info("\n".join(lines))
    return all_passed


if __name__ == "__main__":
    set_seed(SEED)
    X_tr, y_tr, p_tr, X_ho, y_ho, p_ho, X_ind, y_ind, all_genes, audit = load_and_audit_data()
    summary, ho_probs, panel_df, null_stats, cv_patient_leakage = run_benchmark(
        X_tr, y_tr, p_tr, X_ho, y_ho, p_ho, X_ind, y_ind, all_genes
    )

    with open(RESULTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "audit": audit,
                "cv_patient_leakage": cv_patient_leakage,
                "models": summary,
                "inside_loop_permutation_100x": null_stats,
                "n_lasso_genes": len(panel_df),
                "notes": [
                    "CV uses StratifiedGroupKFold grouped by patient_id with inside-fold patient-blocked OLS DGE.",
                    "GSE16134 holdout excludes all 90 GSE10334 patients by exact Patient ID; CIs use 1000x patient-clustered bootstrap.",
                    "GSE23586 (n=6 across 3 paired patients) uses transductive per-cohort z-scoring and is exploratory only.",
                ],
            },
            f,
            indent=2,
        )

    roc_path = plot_roc_comparison(y_ho, ho_probs, summary)
    panel_path = plot_biomarker_panel(panel_df)
    passed = run_report(audit, summary, panel_df, null_stats, cv_patient_leakage, roc_path, panel_path)
    if not passed:
        sys.exit(1)