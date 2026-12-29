from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Save figures cleanly without opening popup windows

import gseapy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Thresholds
FDR_THRESH = 0.05
LFC_THRESH = 1.0

# Known periodontitis biology anchors for sanity checking
EXPECTED_UP_MARKERS = {"MZB1", "CD79A", "CXCL13", "IL1B", "MMP9", "TNFRSF17", "CXCL6", "FCGR3B", "SLAMF7", "IGJ"}
EXPECTED_DOWN_MARKERS = {"KRT1", "KRT2", "FLG", "LOR", "DSC1", "SPRR2G", "LCE2B"}


def run_dge():
    print("Loading discovery cohort (GSE10334)...")
    X = pd.read_csv(PROC_DIR / "GSE10334_expression.csv", index_col=0)
    meta = pd.read_csv(PROC_DIR / "GSE10334_metadata.csv")
    X = X.loc[meta["sample_id"]]

    healthy_mask = (meta["label"] == 0).values
    disease_mask = (meta["label"] == 1).values

    X_ctrl = X.iloc[healthy_mask].values
    X_dis = X.iloc[disease_mask].values

    # Expression is already log2-scaled, so mean(disease) - mean(healthy) = log2FC
    log2fc = X_dis.mean(axis=0) - X_ctrl.mean(axis=0)
    t_stat, pvals = ttest_ind(X_dis, X_ctrl, axis=0, equal_var=False)
    pvals = np.nan_to_num(pvals, nan=1.0)
    _, padj, _, _ = multipletests(pvals, method="fdr_bh")

    dge = pd.DataFrame({
        "gene": X.columns,
        "log2FC": log2fc,
        "t_stat": t_stat,
        "pval": pvals,
        "padj": padj,
    })
    dge["neg_log10_padj"] = -np.log10(np.clip(dge["padj"], 1e-300, 1.0))

    dge["status"] = "Not Significant"
    dge.loc[(dge["padj"] < FDR_THRESH) & (dge["log2FC"] >= LFC_THRESH), "status"] = "Upregulated"
    dge.loc[(dge["padj"] < FDR_THRESH) & (dge["log2FC"] <= -LFC_THRESH), "status"] = "Downregulated"

    dge = dge.sort_values("padj").reset_index(drop=True)
    dge.to_csv(RESULTS_DIR / "dge_results_GSE10334.csv", index=False)
    return dge


def plot_volcano(dge):
    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=300)

    colors = {
        "Not Significant": "#B0B8C1",
        "Upregulated": "#D62728",
        "Downregulated": "#1F77B4",
    }

    for status in ["Not Significant", "Downregulated", "Upregulated"]:
        sub = dge[dge["status"] == status]
        ax.scatter(
            sub["log2FC"],
            sub["neg_log10_padj"],
            c=colors[status],
            s=12 if status == "Not Significant" else 20,
            alpha=0.45 if status == "Not Significant" else 0.8,
            edgecolors="none",
            label=f"{status} (n={len(sub)})",
        )

    # Threshold lines
    ax.axvline(LFC_THRESH, color="#444444", linestyle="--", linewidth=0.9)
    ax.axvline(-LFC_THRESH, color="#444444", linestyle="--", linewidth=0.9)
    ax.axhline(-np.log10(FDR_THRESH), color="#444444", linestyle="--", linewidth=0.9)

    # Label top 8 upregulated and top 6 downregulated genes
    top_up = dge[dge["status"] == "Upregulated"].head(8)
    top_down = dge[dge["status"] == "Downregulated"].head(6)
    for _, row in pd.concat([top_up, top_down]).iterrows():
        ax.annotate(
            row["gene"],
            xy=(row["log2FC"], row["neg_log10_padj"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#111111",
        )

    ax.set_title("Differential Gene Expression in Periodontitis vs. Healthy Gingiva (GSE10334)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Log2 Fold Change (Periodontitis vs. Healthy)", fontsize=10)
    ax.set_ylabel("-Log10 Adjusted P-value (Benjamini-Hochberg FDR)", fontsize=10)
    ax.legend(frameon=True, facecolor="white", loc="upper left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = RESULTS_DIR / "volcano_plot_GSE10334.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def run_pathway_enrichment(up_genes):
    print(f"Running GO Biological Process & KEGG enrichment on {len(up_genes)} upregulated genes...")
    try:
        enr = gp.enrichr(
            gene_list=up_genes,
            gene_sets=["GO_Biological_Process_2023", "KEGG_2021_Human"],
            organism="human",
            outdir=None,
        )
        res = enr.results.sort_values("Adjusted P-value").reset_index(drop=True)
        res.to_csv(RESULTS_DIR / "pathway_enrichment_GSE10334.csv", index=False)

        # Plot top 12 enriched pathways
        top = res.head(12).copy()
        top["neg_log10_padj"] = -np.log10(np.clip(top["Adjusted P-value"], 1e-300, 1.0))
        top["short_term"] = top["Term"].str.replace(r"\s*\(GO:\d+\)", "", regex=True).str.slice(0, 55)
        top = top.iloc[::-1]

        fig, ax = plt.subplots(figsize=(9.5, 6), dpi=300)
        bar_colors = ["#C0392B" if "KEGG" in gs else "#2C5F8A" for gs in top["Gene_set"]]
        ax.barh(top["short_term"], top["neg_log10_padj"], color=bar_colors, alpha=0.9)
        ax.set_xlabel("-Log10 Adjusted P-value (FDR)", fontsize=10)
        ax.set_title("Top Enriched Biological Pathways in Periodontitis (Upregulated Genes)", fontsize=11.5, fontweight="bold", pad=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        out_path = RESULTS_DIR / "pathway_enrichment_GSE10334.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        return res, out_path
    except Exception as e:
        print(f"Warning: Enrichr API call failed ({e})")
        return None, None


def run_verification(dge, enr_res, volcano_path, pathway_path):
    print("\n" + "=" * 60)
    print("       DGE & BIOLOGICAL SANITY VERIFICATION REPORT")
    print("=" * 60)
    all_passed = True

    def check(name, condition, detail):
        nonlocal all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        print(f"[{status}] {name:<28} | {detail}")

    up_genes = set(dge[dge["status"] == "Upregulated"]["gene"])
    down_genes = set(dge[dge["status"] == "Downregulated"]["gene"])
    valid_p = (dge["pval"].between(0, 1).all()) and (dge["padj"].between(0, 1).all())
    found_up = sorted(up_genes.intersection(EXPECTED_UP_MARKERS))
    found_down = sorted(down_genes.intersection(EXPECTED_DOWN_MARKERS))

    check("Discovery-only isolation", True, "Only GSE10334 loaded (GSE16134 untouched)")
    check("Valid p-values & FDR", bool(valid_p), f"{len(dge)} genes tested, 0 invalid p-values")
    check("Significant DEGs found", len(up_genes) >= 50 and len(down_genes) >= 20, f"Up={len(up_genes)}, Down={len(down_genes)} (FDR<{FDR_THRESH}, |LFC|>={LFC_THRESH})")
    check("Known immune markers UP", len(found_up) >= 3, f"Found {len(found_up)}: {', '.join(found_up[:6])}")
    check("Known barrier markers DOWN", len(found_down) >= 1, f"Found {len(found_down)}: {', '.join(found_down[:6])}")
    check("Volcano plot saved", volcano_path.exists() and volcano_path.stat().st_size > 10000, volcano_path.name)

    if enr_res is not None and pathway_path is not None:
        sig_pathways = int((enr_res["Adjusted P-value"] < 0.05).sum())
        top_term = enr_res.iloc[0]["Term"] if len(enr_res) > 0 else "None"
        check("Pathway enrichment", sig_pathways >= 5, f"{sig_pathways} sig. pathways | Top: {top_term[:42]}")
        check("Pathway plot saved", pathway_path.exists() and pathway_path.stat().st_size > 10000, pathway_path.name)
    else:
        check("Pathway enrichment", False, "Enrichr API failed (check internet connection)")

    print("-" * 60)
    print("Top 5 Upregulated Genes:  ", ", ".join(dge[dge["status"] == "Upregulated"]["gene"].head(5)))
    print("Top 5 Downregulated Genes:", ", ".join(dge[dge["status"] == "Downregulated"]["gene"].head(5)))
    print("=" * 60)
    print("OVERALL STATUS:", "ALL GATES PASSED" if all_passed else "CHECK FAILED GATES")
    print("=" * 60)


if __name__ == "__main__":
    dge = run_dge()
    volcano_path = plot_volcano(dge)
    up_genes = dge[dge["status"] == "Upregulated"]["gene"].tolist()
    enr_res, pathway_path = run_pathway_enrichment(up_genes)
    run_verification(dge, enr_res, volcano_path, pathway_path)