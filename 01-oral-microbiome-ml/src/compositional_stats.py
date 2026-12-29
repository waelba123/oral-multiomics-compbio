"""
Compositional Diversity, Marginal PERMANOVA, PERMDISP, and Differential Abundance (PRJNA774299).

Methods:
    - Prevalence filter (>=10% of samples) on raw taxon counts (n=122).
    - Centered Log-Ratio (CLR) transform at pseudocount=0.5, with sensitivity audit at 0.1 and 1.0.
    - Alpha diversity (Shannon) adjusted for log(read_depth), Smoking, and Run_number.
    - Marginal (Type III) PERMANOVA on Aitchison distance via Freedman-Lane permutations (999x;
      min attainable p = 0.001), reporting marginal_R2 (SS_effect / SS_total).
    - PERMDISP (distance-to-centroid homogeneity test, 999 permutations) for Periodontitis,
      Smoking, and Run_number.
    - Confounder-adjusted CLR OLS relative differential abundance (BH-FDR < 0.05) with explicit
      taxonomic rank (Genus vs. Higher_Rank_Fallback) and clinical PPD/CAL Spearman correlations.
"""

import json
import sys
from typing import Dict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

from config import (
    CLR_PSEUDOCOUNT,
    MIN_PREVALENCE,
    N_PERMANOVA_PERMS,
    PROC_DIR,
    RESULTS_DIR,
    SEED,
    SENSITIVITY_PSEUDOCOUNTS,
    clr_transform,
    setup_logger,
)

logger = setup_logger("compositional_stats")


def shannon_index(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=1, keepdims=True)
    p = counts / np.maximum(totals, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0, np.log(p), 0.0)
    return -np.sum(p * log_p, axis=1)


def marginal_permanova_aitchison(
    Z_clr: np.ndarray,
    design_df: pd.DataFrame,
    n_perms: int = N_PERMANOVA_PERMS,
    seed: int = SEED,
) -> Dict[str, Dict[str, float]]:
    """
    Marginal (Type III) PERMANOVA on Aitchison distance via Freedman-Lane permutations.
    Reports marginal_R2 = SS_effect / SS_total (matching vegan::adonis2 by="margin").
    """
    rng = np.random.default_rng(seed)
    n = Z_clr.shape[0]
    Z_c = Z_clr - Z_clr.mean(axis=0, keepdims=True)
    ss_total = float(np.sum(Z_c ** 2))

    X_full = sm.add_constant(design_df.values.astype(np.float64), has_constant="add")
    p_full = X_full.shape[1]
    dof_resid = n - p_full

    Q_full, _ = np.linalg.qr(X_full)
    ss_full = float(np.sum((Q_full.T @ Z_c) ** 2))
    ss_resid = ss_total - ss_full

    results: Dict[str, Dict[str, float]] = {}
    for j, col in enumerate(design_df.columns):
        col_idx = j + 1
        X_red = np.delete(X_full, col_idx, axis=1)
        Q_red, _ = np.linalg.qr(X_red)

        Z_hat_red = Q_red @ (Q_red.T @ Z_c)
        E_red = Z_c - Z_hat_red

        x_k = X_full[:, col_idx]
        u_k = x_k - Q_red @ (Q_red.T @ x_k)
        u_k = u_k / np.linalg.norm(u_k)

        ss_k = float(np.sum((u_k @ Z_c) ** 2))
        r2_k = ss_k / ss_total
        f_obs = (ss_k / 1.0) / (ss_resid / dof_resid)

        exceed = 0
        e_norm2 = float(np.sum(E_red ** 2))
        for _ in range(n_perms):
            E_perm = E_red[rng.permutation(n)]
            ss_k_perm = float(np.sum((u_k @ E_perm) ** 2))
            ss_proj_full = float(np.sum((Q_full.T @ E_perm) ** 2))
            ss_resid_perm = max(e_norm2 - ss_proj_full, 1e-12)
            f_perm = ss_k_perm / (ss_resid_perm / dof_resid)
            if f_perm >= f_obs - 1e-12:
                exceed += 1

        pval = (exceed + 1.0) / (n_perms + 1.0)
        results[col] = {"marginal_R2": r2_k, "pseudo_F": f_obs, "p_value": pval}

    return results


def permdisp_aitchison(
    Z_clr: np.ndarray,
    group_vec: np.ndarray,
    n_perms: int = N_PERMANOVA_PERMS,
    seed: int = SEED,
) -> Dict[str, float]:
    """Permutation test for homogeneity of multivariate dispersions (distance to group centroid)."""
    rng = np.random.default_rng(seed)
    g = np.asarray(group_vec, dtype=int)

    def _f_and_means(labels: np.ndarray):
        m0 = labels == 0
        m1 = labels == 1
        d0 = np.linalg.norm(Z_clr[m0] - Z_clr[m0].mean(axis=0, keepdims=True), axis=1)
        d1 = np.linalg.norm(Z_clr[m1] - Z_clr[m1].mean(axis=0, keepdims=True), axis=1)
        all_d = np.concatenate([d0, d1])
        grand = all_d.mean()
        ss_between = len(d0) * (d0.mean() - grand) ** 2 + len(d1) * (d1.mean() - grand) ** 2
        ss_within = np.sum((d0 - d0.mean()) ** 2) + np.sum((d1 - d1.mean()) ** 2)
        f_val = ss_between / max(ss_within / (len(all_d) - 2), 1e-12)
        return float(f_val), float(d0.mean()), float(d1.mean())

    f_obs, mean_0, mean_1 = _f_and_means(g)
    exceed = 0
    for _ in range(n_perms):
        f_perm, _, _ = _f_and_means(rng.permutation(g))
        if f_perm >= f_obs - 1e-12:
            exceed += 1

    return {
        "mean_dist_group0": mean_0,
        "mean_dist_group1": mean_1,
        "F_stat": f_obs,
        "p_value": float((exceed + 1.0) / (n_perms + 1.0)),
    }


def run_clr_ols_da(
    Z_clr: np.ndarray,
    genera: pd.Index,
    design_df: pd.DataFrame,
) -> pd.DataFrame:
    """Confounder-adjusted OLS per taxon: CLR_g ~ Periodontitis + Smoking + Run + log_depth."""
    X = sm.add_constant(design_df.values.astype(np.float64), has_constant="add")
    n, p = X.shape
    dof = n - p
    XtX_inv = np.linalg.inv(X.T @ X)
    coefs = XtX_inv @ (X.T @ Z_clr)
    resid = Z_clr - X @ coefs
    s2 = np.sum(resid ** 2, axis=0) / dof

    beta = coefs[1]
    se = np.sqrt(np.maximum(s2 * XtX_inv[1, 1], 1e-12))
    t_stat = beta / se
    pval = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)
    _, padj, _, _ = multipletests(pval, method="fdr_bh")

    return pd.DataFrame({
        "genus": genera,
        "clr_beta_perio": beta,
        "se": se,
        "t_stat": t_stat,
        "pval": pval,
        "padj": padj,
    })


def plot_aitchison_pca(
    Z_clr: np.ndarray,
    meta: pd.DataFrame,
    perm_res: Dict[str, Dict[str, float]],
) -> None:
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(Z_clr)
    var1, var2 = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(7.8, 6), dpi=300)
    styles = [
        (0, 0, "#1F77B4", "o", "Healthy — Non-smoker"),
        (0, 1, "#1F77B4", "^", "Healthy — Smoker"),
        (1, 0, "#D62728", "o", "Periodontitis — Non-smoker"),
        (1, 1, "#D62728", "^", "Periodontitis — Smoker"),
    ]
    for lbl, smk, color, marker, text in styles:
        mask = (meta["label"].values == lbl) & (meta["smoking_binary"].values == smk)
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, marker=marker, s=52, alpha=0.82,
            edgecolors="white", linewidths=0.5, label=f"{text} (n={mask.sum()})",
        )

    p_perio = perm_res["periodontitis"]
    p_smoke = perm_res["smoking"]
    p_run = perm_res["run_number"]
    subtitle = (
        f"Marginal PERMANOVA (999 perms): Periodontitis R²={p_perio['marginal_R2']:.3f} (p={p_perio['p_value']:.3f}) | "
        f"Smoking R²={p_smoke['marginal_R2']:.3f} (p={p_smoke['p_value']:.3f}) | "
        f"Run R²={p_run['marginal_R2']:.3f} (p={p_run['p_value']:.3f})"
    )
    ax.set_title("Aitchison PCA of Salivary Microbiome (PRJNA774299, n=122)", fontsize=11.5, fontweight="bold", pad=16)
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8, color="#444444")
    ax.set_xlabel(f"PC1 ({var1:.1f}% variance)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var2:.1f}% variance)", fontsize=10)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "aitchison_pca.png", dpi=300)
    plt.close()


def plot_differential_abundance(da_df: pd.DataFrame) -> None:
    sig = da_df[da_df["padj"] < 0.05].copy()
    if len(sig) == 0:
        top = da_df.nsmallest(15, "pval").copy()
        title_note = "Top 15 Taxa by Unadjusted p-value (None < FDR 0.05)"
    else:
        top_up = sig[sig["clr_beta_perio"] > 0].nlargest(10, "clr_beta_perio")
        top_dn = sig[sig["clr_beta_perio"] < 0].nsmallest(10, "clr_beta_perio")
        top = pd.concat([top_dn, top_up]).sort_values("clr_beta_perio")
        title_note = f"Confounder-Adjusted Compositional Associations ({len(sig)} taxa at FDR < 0.05)"

    labels = [
        f"{g} *" if r != "Genus" else g
        for g, r in zip(top["genus"], top["tax_rank"])
    ]
    fig, ax = plt.subplots(figsize=(8.6, 6), dpi=300)
    colors = ["#D62728" if b > 0 else "#1F77B4" for b in top["clr_beta_perio"]]
    ax.barh(labels, top["clr_beta_perio"], color=colors, alpha=0.88)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_title(title_note, fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Adjusted Relative CLR Effect (Periodontitis − Healthy | * = Higher-Rank Fallback)", fontsize=9.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "differential_abundance.png", dpi=300)
    plt.close()


def main() -> None:
    counts_df = pd.read_csv(PROC_DIR / "genus_counts.csv", index_col=0)
    meta = pd.read_csv(PROC_DIR / "metadata.csv")
    ranks_df = pd.read_csv(PROC_DIR / "taxa_ranks.csv").set_index("genus")
    counts_df = counts_df.loc[meta["sample-id"]]

    prevalence = (counts_df > 0).mean(axis=0)
    kept_genera = prevalence[prevalence >= MIN_PREVALENCE].index
    counts_filt = counts_df[kept_genera]
    logger.info(f"Prevalence filter (>={int(MIN_PREVALENCE*100)}%): kept {len(kept_genera)}/{counts_df.shape[1]} taxa.")

    design_df = pd.DataFrame({
        "periodontitis": meta["label"].astype(float),
        "smoking": meta["smoking_binary"].astype(float),
        "run_number": (meta["Run_number"] == 2).astype(float),
        "log_depth": np.log10(meta["read_depth"].astype(float)),
    })

    shannon = shannon_index(counts_df.values)
    alpha_model = sm.OLS(shannon, sm.add_constant(design_df)).fit()
    alpha_summary = {
        "healthy_median": float(np.median(shannon[meta["label"] == 0])),
        "perio_median": float(np.median(shannon[meta["label"] == 1])),
        "adj_beta_perio": float(alpha_model.params["periodontitis"]),
        "adj_pval_perio": float(alpha_model.pvalues["periodontitis"]),
        "adj_pval_smoking": float(alpha_model.pvalues["smoking"]),
        "adj_pval_depth": float(alpha_model.pvalues["log_depth"]),
    }

    Z_primary = clr_transform(counts_filt.values, pseudocount=CLR_PSEUDOCOUNT)

    logger.info(f"Running marginal PERMANOVA and PERMDISP ({N_PERMANOVA_PERMS} permutations)...")
    perm_res = marginal_permanova_aitchison(Z_primary, design_df)
    permdisp_res = {
        "periodontitis": permdisp_aitchison(Z_primary, meta["label"].values, seed=SEED + 1),
        "smoking": permdisp_aitchison(Z_primary, meta["smoking_binary"].values, seed=SEED + 2),
        "run_number": permdisp_aitchison(Z_primary, (meta["Run_number"] == 2).astype(int).values, seed=SEED + 3),
    }

    da_primary = run_clr_ols_da(Z_primary, kept_genera, design_df)
    da_primary["tax_rank"] = da_primary["genus"].map(ranks_df["tax_rank"]).fillna("Higher_Rank_Fallback")

    ppd = pd.to_numeric(meta["PPD_total"], errors="coerce").values
    cal = pd.to_numeric(meta["CAL_total"], errors="coerce").values
    valid_ppd = ~np.isnan(ppd)
    valid_cal = ~np.isnan(cal)
    da_primary["spearman_r_PPD"] = [stats.spearmanr(Z_primary[valid_ppd, i], ppd[valid_ppd]).statistic for i in range(Z_primary.shape[1])]
    da_primary["spearman_r_CAL"] = [stats.spearmanr(Z_primary[valid_cal, i], cal[valid_cal]).statistic for i in range(Z_primary.shape[1])]
    da_primary = da_primary.sort_values("pval").reset_index(drop=True)
    da_primary.to_csv(RESULTS_DIR / "differential_abundance.csv", index=False)

    sig_df = da_primary[da_primary["padj"] < 0.05]
    n_sig_genus = int((sig_df["tax_rank"] == "Genus").sum())
    n_sig_higher = int((sig_df["tax_rank"] != "Genus").sum())

    sensitivity: Dict[str, Dict[str, float]] = {}
    base_sig = set(sig_df["genus"])
    base_betas = da_primary.set_index("genus")["clr_beta_perio"]
    for pc in SENSITIVITY_PSEUDOCOUNTS:
        if pc == CLR_PSEUDOCOUNT:
            continue
        Z_alt = clr_transform(counts_filt.values, pseudocount=pc)
        da_alt = run_clr_ols_da(Z_alt, kept_genera, design_df)
        alt_sig = set(da_alt.loc[da_alt["padj"] < 0.05, "genus"])
        alt_betas = da_alt.set_index("genus")["clr_beta_perio"].loc[base_betas.index]
        rho = float(stats.spearmanr(base_betas, alt_betas).statistic)
        jaccard = len(base_sig & alt_sig) / max(len(base_sig | alt_sig), 1)
        sensitivity[f"pc_{pc}_vs_{CLR_PSEUDOCOUNT}"] = {
            "effect_size_spearman_rho": rho,
            "n_sig_alt": len(alt_sig),
            "sig_jaccard_overlap": float(jaccard),
        }

    plot_aitchison_pca(Z_primary, meta, perm_res)
    plot_differential_abundance(da_primary)

    summary = {
        "n_samples": int(len(meta)),
        "n_taxa_raw": int(counts_df.shape[1]),
        "n_taxa_filtered": int(len(kept_genera)),
        "alpha_shannon": alpha_summary,
        "marginal_permanova_aitchison": perm_res,
        "permdisp_aitchison": permdisp_res,
        "n_da_fdr05": int(len(base_sig)),
        "n_da_genus_rank": n_sig_genus,
        "n_da_higher_rank": n_sig_higher,
        "top_enriched_perio": da_primary[da_primary["clr_beta_perio"] > 0].head(6)[["genus", "tax_rank", "clr_beta_perio", "padj", "spearman_r_PPD"]].to_dict("records"),
        "top_enriched_healthy": da_primary[da_primary["clr_beta_perio"] < 0].head(6)[["genus", "tax_rank", "clr_beta_perio", "padj", "spearman_r_PPD"]].to_dict("records"),
        "pseudocount_sensitivity": sensitivity,
    }
    with open(RESULTS_DIR / "compositional_stats_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "",
        "=" * 86,
        "      COMPOSITIONAL DIVERSITY, PERMANOVA, PERMDISP & DIFFERENTIAL ABUNDANCE",
        "=" * 86,
        f"Alpha Diversity (Shannon) | Healthy={alpha_summary['healthy_median']:.2f}, Perio={alpha_summary['perio_median']:.2f} "
        f"| Adj beta={alpha_summary['adj_beta_perio']:+.3f} (p={alpha_summary['adj_pval_perio']:.4f})",
        "",
        f"--- Marginal PERMANOVA on Aitchison Distance ({N_PERMANOVA_PERMS} perms; min p={1/(N_PERMANOVA_PERMS+1):.3f}) ---",
    ]
    for k, v in perm_res.items():
        lines.append(f"  {k:<16} | Marginal R² = {v['marginal_R2']:.4f} | Pseudo-F = {v['pseudo_F']:.2f} | p = {v['p_value']:.4f}")

    lines.extend(["", "--- PERMDISP Dispersion Check (Distance to Group Centroid) ---"])
    for k, v in permdisp_res.items():
        lines.append(
            f"  {k:<16} | Mean dist (0 vs 1): {v['mean_dist_group0']:.2f} vs {v['mean_dist_group1']:.2f} "
            f"| F = {v['F_stat']:.2f} | p = {v['p_value']:.4f}"
        )

    lines.extend([
        "",
        f"--- Relative CLR Differential Abundance (FDR < 0.05: {len(base_sig)} total = {n_sig_genus} Genus, {n_sig_higher} Higher-Rank) ---",
        "  Top Periodontitis-enriched: " + ", ".join(
            f"{r['genus']} [{r['tax_rank']}] ({r['clr_beta_perio']:+.2f}, r_PPD={r['spearman_r_PPD']:+.2f})"
            for r in summary["top_enriched_perio"][:5]
        ),
        "  Top Healthy-enriched      : " + ", ".join(
            f"{r['genus']} [{r['tax_rank']}] ({r['clr_beta_perio']:+.2f}, r_PPD={r['spearman_r_PPD']:+.2f})"
            for r in summary["top_enriched_healthy"][:5]
        ),
        "=" * 86,
    ])
    logger.info("\n".join(lines))

    artifacts_ok = all(
        (RESULTS_DIR / f).exists()
        for f in ["differential_abundance.csv", "compositional_stats_summary.json", "aitchison_pca.png", "differential_abundance.png"]
    )
    if not artifacts_ok:
        logger.error("Compositional stats artifact check failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()