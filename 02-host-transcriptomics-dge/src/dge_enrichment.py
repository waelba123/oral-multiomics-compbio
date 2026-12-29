"""
Patient-Blocked Differential Gene Expression (DGE) and Pathway Enrichment on GSE10334.

Model:
    Expression_ij = alpha_i (patient fixed effect) + beta * Disease_ij + eps_ij
    Solved across all measured genes via Frisch-Waugh-Lovell group demeaning to account
    for repeated biopsies per patient (90 patients, 247 biopsies).

Outputs:
    - results/dge_results_GSE10334.csv
    - results/volcano_plot_GSE10334.png
    - results/pathway_enrichment_GSE10334.csv
    - results/pathway_enrichment_GSE10334.png
"""

import sys
from typing import Tuple

import matplotlib
matplotlib.use("Agg")

import gseapy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import PROC_DIR, RESULTS_DIR, setup_logger

logger = setup_logger("dge_enrichment")

FDR_THRESH = 0.05
LOG2FC_THRESH = 1.0


def patient_blocked_ols(
    X: np.ndarray, y: np.ndarray, patient_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Exact patient fixed-effects OLS (gene ~ disease + C(patient_id)) via Frisch-Waugh-Lovell.
    Returns within-patient log2FC (beta), t-statistic, two-sided p-value, and residual DoF.
    """
    uniq_p, inv = np.unique(patient_ids, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)

    y_sums = np.bincount(inv, weights=y.astype(np.float64))
    y_tilde = y.astype(np.float64) - (y_sums / counts)[inv]

    p_sums = np.zeros((len(uniq_p), X.shape[1]), dtype=np.float64)
    np.add.at(p_sums, inv, X)
    X_tilde = X - (p_sums / counts[:, None])[inv]

    denom = float(np.dot(y_tilde, y_tilde))
    beta = (y_tilde @ X_tilde) / denom
    resid = X_tilde - np.outer(y_tilde, beta)

    dof = len(y) - len(uniq_p) - 1
    s2 = np.sum(resid ** 2, axis=0) / dof
    se = np.sqrt(np.maximum(s2 / denom, 1e-12))

    t_stat = beta / se
    pval = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)
    pval = np.where(np.isnan(pval), 1.0, pval)
    return beta, t_stat, pval, dof


def run_dge() -> pd.DataFrame:
    X_df = pd.read_csv(PROC_DIR / "GSE10334_expression.csv", index_col=0)
    meta = pd.read_csv(PROC_DIR / "GSE10334_metadata.csv")
    X_df = X_df.loc[meta["sample_id"]]

    X = X_df.values
    y = meta["label"].values
    patient_ids = meta["patient_id"].values

    logger.info(
        f"Running patient-blocked fixed-effects DGE on GSE10334 "
        f"(n={len(y)} biopsies across {meta['patient_id'].nunique()} patients)..."
    )
    beta, t_stat, pval, dof = patient_blocked_ols(X, y, patient_ids)
    _, padj, _, _ = multipletests(pval, method="fdr_bh")

    dge = pd.DataFrame({
        "gene": X_df.columns,
        "log2FC": beta,
        "t_stat": t_stat,
        "pval": pval,
        "padj": padj,
        "neg_log10_padj": -np.log10(np.clip(padj, 1e-300, 1.0)),
    })

    dge["status"] = "Not Significant"
    dge.loc[(dge["padj"] < FDR_THRESH) & (dge["log2FC"] >= LOG2FC_THRESH), "status"] = "Upregulated"
    dge.loc[(dge["padj"] < FDR_THRESH) & (dge["log2FC"] <= -LOG2FC_THRESH), "status"] = "Downregulated"
    dge = dge.sort_values("pval").reset_index(drop=True)

    dge.to_csv(RESULTS_DIR / "dge_results_GSE10334.csv", index=False)
    n_up = int((dge["status"] == "Upregulated").sum())
    n_down = int((dge["status"] == "Downregulated").sum())
    logger.info(f"DGE complete (residual DoF={dof}): {n_up} Upregulated, {n_down} Downregulated (FDR<0.05, |log2FC|>=1).")
    return dge


def plot_volcano(dge: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    colors = {"Upregulated": "#D62728", "Downregulated": "#1F77B4", "Not Significant": "#BDBDBD"}

    for status in ["Not Significant", "Downregulated", "Upregulated"]:
        sub = dge[dge["status"] == status]
        alpha = 0.35 if status == "Not Significant" else 0.85
        size = 10 if status == "Not Significant" else 18
        ax.scatter(
            sub["log2FC"], sub["neg_log10_padj"],
            c=colors[status], s=size, alpha=alpha,
            label=f"{status} ({len(sub)})", edgecolors="none",
        )

    ax.axhline(-np.log10(FDR_THRESH), color="#444444", linestyle="--", lw=1)
    ax.axvline(LOG2FC_THRESH, color="#444444", linestyle="--", lw=1)
    ax.axvline(-LOG2FC_THRESH, color="#444444", linestyle="--", lw=1)

    top_up = dge[dge["status"] == "Upregulated"].nlargest(6, "log2FC")
    top_down = dge[dge["status"] == "Downregulated"].nsmallest(5, "log2FC")
    for _, row in pd.concat([top_up, top_down]).iterrows():
        ax.annotate(
            row["gene"], (row["log2FC"], row["neg_log10_padj"]),
            fontsize=8, fontweight="bold", xytext=(3, 3), textcoords="offset points",
        )

    ax.set_title("Patient-Blocked DGE: Periodontitis vs. Healthy Gingiva (GSE10334, 90 Patients)", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Within-Patient log2 Fold Change (Periodontitis - Healthy)", fontsize=10)
    ax.set_ylabel("-log10(BH-Adjusted p-value)", fontsize=10)
    ax.legend(frameon=True, facecolor="white", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "volcano_plot_GSE10334.png", dpi=300)
    plt.close()


def run_enrichment(dge: pd.DataFrame) -> pd.DataFrame:
    up_genes = dge.loc[dge["status"] == "Upregulated", "gene"].tolist()
    bg_genes = dge["gene"].tolist()
    logger.info(
        f"Running Enrichr pathway enrichment on {len(up_genes)} upregulated genes "
        f"using {len(bg_genes)} measured GPL570 genes as custom background..."
    )

    enr = gp.enrichr(
        gene_list=up_genes,
        gene_sets=["GO_Biological_Process_2023", "KEGG_2021_Human"],
        organism="human",
        background=bg_genes,
        outdir=None,
    )
    res = enr.results.sort_values("Adjusted P-value").reset_index(drop=True)
    res.to_csv(RESULTS_DIR / "pathway_enrichment_GSE10334.csv", index=False)

    top = res.head(12).copy()
    top["neg_log10_padj"] = -np.log10(np.clip(top["Adjusted P-value"], 1e-300, 1.0))
    top["short_term"] = top["Term"].str.replace(r"\s*\(GO:\d+\)", "", regex=True).str.slice(0, 52)
    top = top.iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    ax.barh(top["short_term"], top["neg_log10_padj"], color="#D62728", alpha=0.88)
    ax.axvline(-np.log10(0.05), color="#333333", linestyle="--", lw=1)
    ax.set_title(
        f"Top Enriched Pathways (Upregulated DEGs vs. {len(bg_genes):,}-Gene Array Background)",
        fontsize=11, fontweight="bold", pad=12,
    )
    ax.set_xlabel("-log10(Adjusted P-value)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pathway_enrichment_GSE10334.png", dpi=300)
    plt.close()
    return res


if __name__ == "__main__":
    dge = run_dge()
    plot_volcano(dge)
    enr_res = run_enrichment(dge)

    artifacts_ok = all(
        (RESULTS_DIR / f).exists()
        for f in [
            "dge_results_GSE10334.csv",
            "volcano_plot_GSE10334.png",
            "pathway_enrichment_GSE10334.csv",
            "pathway_enrichment_GSE10334.png",
        ]
    )
    if not artifacts_ok or len(enr_res) == 0:
        logger.error("DGE / enrichment artifact check failed. Halting pipeline.")
        sys.exit(1)

    logger.info("Top 5 upregulated genes: " + ", ".join(dge[dge["status"] == "Upregulated"].nlargest(5, "log2FC")["gene"]))
    logger.info("Top 5 downregulated genes: " + ", ".join(dge[dge["status"] == "Downregulated"].nsmallest(5, "log2FC")["gene"]))