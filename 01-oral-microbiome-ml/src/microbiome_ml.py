"""
Leak-Free Compositional ML & Autoencoder Ablation Benchmark (PRJNA774299).

Validation Tiers:
    1. 5-Fold Stratified CV (n=122 unique subjects) with strictly inside-fold prevalence
       filtering (>=10%), CLR transform (pseudocount=0.5), and StandardScaler.
    2. Cross-Run Batch Transfer (Train Run 1 -> Test Run 2, and Train Run 2 -> Test Run 1)
       to directly evaluate robustness across Illumina MiSeq runs.

Models:
    - Clinical Baseline (Smoking only)
    - PCA (15 PCs) + L2 Logistic Regression
    - LASSO (L1 Logistic Regression)
    - XGBoost
    - PyTorch Autoencoder (16-D latent) + L2 Logistic Regression (optional nonlinear ablation)

Outputs:
    - results/ml_metrics_summary.json
    - results/lasso_taxa_panel.csv
    - results/roc_cv_and_crossrun.png
    - results/lasso_taxa_panel.png
"""

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from config import (
    AE_EPOCHS,
    AE_LATENT_DIM,
    AE_LR,
    CLR_PSEUDOCOUNT,
    MIN_PREVALENCE,
    N_BOOTSTRAP,
    N_CV_FOLDS,
    N_PERMUTATIONS,
    PROC_DIR,
    RESULTS_DIR,
    SEED,
    clr_transform,
    setup_logger,
)

logger = setup_logger("microbiome_ml")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MicrobiomeAutoencoder(nn.Module):
    """Lightweight symmetric autoencoder for CLR-transformed genus profiles."""

    def __init__(self, in_dim: int, latent_dim: int = AE_LATENT_DIM) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, in_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def preprocess_split(
    counts_tr: np.ndarray, counts_te: np.ndarray, min_prev: float = MIN_PREVALENCE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inside-split prevalence filter, CLR transform, and training-only StandardScaler."""
    keep_mask = (counts_tr > 0).mean(axis=0) >= min_prev
    Z_tr = clr_transform(counts_tr[:, keep_mask], pseudocount=CLR_PSEUDOCOUNT)
    Z_te = clr_transform(counts_te[:, keep_mask], pseudocount=CLR_PSEUDOCOUNT)
    scaler = StandardScaler()
    return scaler.fit_transform(Z_tr), scaler.transform(Z_te), keep_mask


def fit_predict_ae_logreg(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int = SEED
) -> np.ndarray:
    """Train unsupervised PyTorch autoencoder strictly on X_tr, then fit L2 LogReg on latent Z."""
    set_seed(seed)
    ae = MicrobiomeAutoencoder(X_tr.shape[1], AE_LATENT_DIM).to(DEVICE)
    opt = torch.optim.AdamW(ae.parameters(), lr=AE_LR, weight_decay=1e-3)
    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32)),
        batch_size=16, shuffle=True,
    )
    ae.train()
    for _ in range(AE_EPOCHS):
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            recon, _ = ae(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()

    ae.eval()
    with torch.no_grad():
        _, Z_tr = ae(torch.tensor(X_tr, dtype=torch.float32, device=DEVICE))
        _, Z_te = ae(torch.tensor(X_te, dtype=torch.float32, device=DEVICE))
        Z_tr_np, Z_te_np = Z_tr.cpu().numpy(), Z_te.cpu().numpy()

    clf = LogisticRegression(C=0.5, class_weight="balanced", random_state=seed, max_iter=2000)
    clf.fit(Z_tr_np, y_tr)
    return clf.predict_proba(Z_te_np)[:, 1]


def fit_predict_all_models(
    counts_tr: np.ndarray,
    smoke_tr: np.ndarray,
    y_tr: np.ndarray,
    counts_te: np.ndarray,
    smoke_te: np.ndarray,
    seed: int = SEED,
) -> Dict[str, np.ndarray]:
    X_tr, X_te, _ = preprocess_split(counts_tr, counts_te)
    probs: Dict[str, np.ndarray] = {}

    # 1. Clinical Baseline (Smoking only)
    clf_smoke = LogisticRegression(class_weight="balanced", random_state=seed)
    clf_smoke.fit(smoke_tr.reshape(-1, 1), y_tr)
    probs["Smoking Baseline"] = clf_smoke.predict_proba(smoke_te.reshape(-1, 1))[:, 1]

    # 2. PCA (15 PCs) + L2 Logistic Regression
    n_pcs = min(15, X_tr.shape[0] - 1, X_tr.shape[1])
    pca = PCA(n_components=n_pcs, random_state=seed)
    Z_tr_pca = pca.fit_transform(X_tr)
    Z_te_pca = pca.transform(X_te)
    clf_pca = LogisticRegression(C=0.5, class_weight="balanced", random_state=seed, max_iter=2000)
    clf_pca.fit(Z_tr_pca, y_tr)
    probs["PCA + LogReg"] = clf_pca.predict_proba(Z_te_pca)[:, 1]

    # 3. LASSO (L1 Logistic Regression)
    clf_lasso = LogisticRegression(
        l1_ratio=1.0, C=0.25, solver="liblinear", class_weight="balanced", random_state=seed, max_iter=2000
    )
    clf_lasso.fit(X_tr, y_tr)
    probs["LASSO (L1)"] = clf_lasso.predict_proba(X_te)[:, 1]

    # 4. XGBoost
    pos_ratio = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=pos_ratio, eval_metric="logloss", random_state=seed,
    )
    xgb.fit(X_tr, y_tr)
    probs["XGBoost"] = xgb.predict_proba(X_te)[:, 1]

    # 5. PyTorch Autoencoder + L2 LogReg (optional nonlinear ablation)
    probs["PyTorch AE + LogReg"] = fit_predict_ae_logreg(X_tr, y_tr, X_te, seed=seed)

    return probs


def bootstrap_auc_ci(
    y_true: np.ndarray, probs: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = SEED
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], probs[idx])))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def evaluate(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    ci_lo, ci_hi = bootstrap_auc_ci(y_true, probs)
    h_mask = y_true == 0
    p_mask = y_true == 1
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "auc_ci_low": ci_lo,
        "auc_ci_high": ci_hi,
        "balanced_acc": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "healthy_correct": int(((preds == 0) & h_mask).sum()),
        "healthy_total": int(h_mask.sum()),
        "perio_correct": int(((preds == 1) & p_mask).sum()),
        "perio_total": int(p_mask.sum()),
    }


def plot_rocs(
    y: np.ndarray,
    oof_probs: Dict[str, np.ndarray],
    xrun_probs: Dict[str, np.ndarray],
    cv_summary: Dict[str, Dict[str, float]],
    xrun_summary: Dict[str, Dict[str, float]],
) -> Path:
    palette = {
        "Smoking Baseline": "#7F7F7F",
        "PCA + LogReg": "#1F77B4",
        "LASSO (L1)": "#FF7F0E",
        "XGBoost": "#2CA02C",
        "PyTorch AE + LogReg": "#D62728",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

    for ax, probs_dict, summ, title in [
        (axes[0], oof_probs, cv_summary, "A. 5-Fold Stratified CV (Out-of-Fold, n=122)"),
        (axes[1], xrun_probs, xrun_summary, "B. Cross-Run Batch Transfer (Run 1 ↔ Run 2, n=122)"),
    ]:
        for name, probs in probs_dict.items():
            fpr, tpr, _ = roc_curve(y, probs)
            m = summ[name]
            ls = "--" if name == "Smoking Baseline" else "-"
            ax.plot(
                fpr, tpr, lw=2.1, linestyle=ls, color=palette[name],
                label=f"{name} ({m['roc_auc']:.3f} [{m['auc_ci_low']:.2f}, {m['auc_ci_high']:.2f}])",
            )
        ax.plot([0, 1], [0, 1], linestyle=":", color="#AAAAAA", lw=1.2)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("False Positive Rate", fontsize=9.5)
        ax.set_ylabel("True Positive Rate", fontsize=9.5)
        ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = RESULTS_DIR / "roc_cv_and_crossrun.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_lasso_panel(panel_df: pd.DataFrame) -> Path:
    top = panel_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    colors = ["#D62728" if w > 0 else "#1F77B4" for w in top["lasso_weight"]]
    ax.barh(top["genus"], top["lasso_weight"], color=colors, alpha=0.9)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_title(
        f"LASSO Salivary Microbiome Panel (Top {len(top)} of {len(panel_df)} Selected Genera)",
        fontsize=11, fontweight="bold", pad=12,
    )
    ax.set_xlabel("L1 Logistic Regression Weight (+ Periodontitis | − Healthy)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = RESULTS_DIR / "lasso_taxa_panel.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def main() -> None:
    set_seed(SEED)
    counts_df = pd.read_csv(PROC_DIR / "genus_counts.csv", index_col=0)
    meta = pd.read_csv(PROC_DIR / "metadata.csv")
    counts_df = counts_df.loc[meta["sample-id"]]

    counts = counts_df.values
    genera = counts_df.columns.tolist()
    y = meta["label"].values
    smoke = meta["smoking_binary"].values
    runs = meta["Run_number"].values
    biosamples = meta["BioSample"].values

    model_names = ["Smoking Baseline", "PCA + LogReg", "LASSO (L1)", "XGBoost", "PyTorch AE + LogReg"]

    # Tier 1: 5-Fold Stratified CV (all 122 subjects are unique)
    logger.info(f"Running {N_CV_FOLDS}-fold Stratified CV (inside-fold CLR + scaling, device={DEVICE})...")
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    oof_probs = {m: np.zeros(len(y), dtype=np.float64) for m in model_names}
    cv_subject_overlap = 0

    for fold, (tr_idx, va_idx) in enumerate(skf.split(counts, y), start=1):
        cv_subject_overlap += len(set(biosamples[tr_idx]).intersection(set(biosamples[va_idx])))
        fold_probs = fit_predict_all_models(
            counts[tr_idx], smoke[tr_idx], y[tr_idx], counts[va_idx], smoke[va_idx], seed=SEED + fold
        )
        for m in model_names:
            oof_probs[m][va_idx] = fold_probs[m]

    # Tier 2: Cross-Run Batch Transfer (Run 1 -> Run 2 and Run 2 -> Run 1)
    logger.info("Running Cross-Run Batch Transfer (Run 1 <-> Run 2)...")
    xrun_probs = {m: np.zeros(len(y), dtype=np.float64) for m in model_names}
    xrun_subject_overlap = 0
    for test_run in (1, 2):
        tr_idx = np.where(runs != test_run)[0]
        te_idx = np.where(runs == test_run)[0]
        xrun_subject_overlap += len(set(biosamples[tr_idx]).intersection(set(biosamples[te_idx])))
        run_probs = fit_predict_all_models(
            counts[tr_idx], smoke[tr_idx], y[tr_idx], counts[te_idx], smoke[te_idx], seed=SEED + 100 + test_run
        )
        for m in model_names:
            xrun_probs[m][te_idx] = run_probs[m]

    cv_summary = {m: evaluate(y, oof_probs[m]) for m in model_names}
    xrun_summary = {m: evaluate(y, xrun_probs[m]) for m in model_names}

    # Final LASSO panel fit on full cohort (for interpretation only)
    X_all, _, keep_mask = preprocess_split(counts, counts)
    kept_names = [g for g, k in zip(genera, keep_mask) if k]
    lasso_full = LogisticRegression(
        l1_ratio=1.0, C=0.25, solver="liblinear", class_weight="balanced", random_state=SEED, max_iter=2000
    )
    lasso_full.fit(X_all, y)
    panel_df = pd.DataFrame({"genus": kept_names, "lasso_weight": lasso_full.coef_[0]})
    panel_df = panel_df[panel_df["lasso_weight"].abs() > 1e-6].copy()
    panel_df["abs_weight"] = panel_df["lasso_weight"].abs()
    panel_df = panel_df.sort_values("abs_weight", ascending=False).drop(columns=["abs_weight"]).reset_index(drop=True)
    panel_df.to_csv(RESULTS_DIR / "lasso_taxa_panel.csv", index=False)

    # Inside-loop 100x label-shuffle sanity check (using Run 1 -> Run 2 split)
    logger.info(f"Running {N_PERMUTATIONS}-iteration inside-loop label-shuffle sanity check...")
    rng = np.random.default_rng(SEED)
    tr_r1 = np.where(runs == 1)[0]
    te_r2 = np.where(runs == 2)[0]
    null_aucs: List[float] = []
    for i in range(N_PERMUTATIONS):
        y_shuf = rng.permutation(y[tr_r1])
        X_tr_n, X_te_n, _ = preprocess_split(counts[tr_r1], counts[te_r2])
        clf_n = LogisticRegression(
            l1_ratio=1.0, C=0.25, solver="liblinear", class_weight="balanced", random_state=SEED + i, max_iter=2000
        )
        clf_n.fit(X_tr_n, y_shuf)
        null_aucs.append(float(roc_auc_score(y[te_r2], clf_n.predict_proba(X_te_n)[:, 1])))

    null_stats = {"mean_auc": float(np.mean(null_aucs)), "std_auc": float(np.std(null_aucs))}

    roc_path = plot_rocs(y, oof_probs, xrun_probs, cv_summary, xrun_summary)
    panel_path = plot_lasso_panel(panel_df)

    with open(RESULTS_DIR / "ml_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_samples": int(len(y)),
                "cv_5fold_oof": cv_summary,
                "cross_run_transfer": xrun_summary,
                "inside_loop_permutation_100x": null_stats,
                "n_lasso_genera": len(panel_df),
                "top_lasso_genera": panel_df.head(10).to_dict("records"),
            },
            f,
            indent=2,
        )

    # Integrity gates (strictly separated from performance metrics)
    lines = [
        "",
        "=" * 96,
        "                 MICROBIOME INTEGRITY GATES & BENCHMARK REPORT",
        "=" * 96,
        "--- Pipeline Integrity Gates ---",
    ]
    all_passed = True

    def check(name: str, condition: bool, detail: str) -> None:
        nonlocal all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        lines.append(f"[{status}] {name:<30} | {detail}")

    check("CV subject isolation", cv_subject_overlap == 0, f"Shared BioSamples across CV folds = {cv_subject_overlap}")
    check("Cross-run subject isolation", xrun_subject_overlap == 0, f"Shared BioSamples across Run 1 / Run 2 = {xrun_subject_overlap}")
    check(
        f"Label-shuffle sanity ({N_PERMUTATIONS}x)",
        0.35 <= null_stats["mean_auc"] <= 0.65,
        f"Inside-loop shuffled AUC = {null_stats['mean_auc']:.3f} +/- {null_stats['std_auc']:.3f} (target-alignment check)",
    )
    check("Saved output artifacts", roc_path.exists() and panel_path.exists(), f"{roc_path.name}, {panel_path.name}")

    lines.extend([
        "",
        "--- Tier 1: 5-Fold Stratified CV (Out-of-Fold, n=122) ---",
        f"{'Model':<21} | {'OOF AUC [95% CI]':<22} | {'Healthy / Perio Hits':<20} | {'BalAcc / MacF1 / MCC'}",
        "-" * 96,
    ])
    for name in model_names:
        m = cv_summary[name]
        auc_s = f"{m['roc_auc']:.3f} [{m['auc_ci_low']:.2f}, {m['auc_ci_high']:.2f}]"
        hit_s = f"{m['healthy_correct']}/{m['healthy_total']} | {m['perio_correct']}/{m['perio_total']}"
        imb_s = f"{m['balanced_acc']:.2f} / {m['macro_f1']:.2f} / {m['mcc']:.2f}"
        lines.append(f"{name:<21} | {auc_s:<22} | {hit_s:<20} | {imb_s}")

    lines.extend([
        "",
        "--- Tier 2: Cross-Run Batch Transfer (Run 1 <-> Run 2, n=122) ---",
        f"{'Model':<21} | {'X-Run AUC [95% CI]':<22} | {'Healthy / Perio Hits':<20} | {'BalAcc / MacF1 / MCC'}",
        "-" * 96,
    ])
    for name in model_names:
        m = xrun_summary[name]
        auc_s = f"{m['roc_auc']:.3f} [{m['auc_ci_low']:.2f}, {m['auc_ci_high']:.2f}]"
        hit_s = f"{m['healthy_correct']}/{m['healthy_total']} | {m['perio_correct']}/{m['perio_total']}"
        imb_s = f"{m['balanced_acc']:.2f} / {m['macro_f1']:.2f} / {m['mcc']:.2f}"
        lines.append(f"{name:<21} | {auc_s:<22} | {hit_s:<20} | {imb_s}")

    lines.extend([
        "",
        f"Final LASSO Panel ({len(panel_df)} genera): " + ", ".join(panel_df["genus"].head(8).tolist()),
        "=" * 96,
        "INTEGRITY STATUS: " + ("ALL INTEGRITY GATES PASSED" if all_passed else "INTEGRITY CHECK FAILED"),
        "=" * 96,
    ])
    logger.info("\n".join(lines))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()