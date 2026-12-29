"""
Automated PRJNA774299 Oral 16S Ingestion, Depth QC, and Taxon Aggregation with Rank Tracking.

Outputs:
    - data/processed/genus_counts.csv   (samples x taxa raw integer counts, n=122)
    - data/processed/taxa_ranks.csv     (explicit tax_rank: Genus vs. Higher_Rank_Fallback)
    - data/processed/metadata.csv       (aligned clinical, smoking, run, and depth metadata)
"""

import re
import sys
import urllib.request
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    BASE_URL,
    MIN_READ_DEPTH,
    PROC_DIR,
    RAW_DIR,
    RAW_FILES,
    setup_logger,
)

logger = setup_logger("fetch_microbiome")


def download_if_missing() -> None:
    for _, fname in RAW_FILES.items():
        dest = RAW_DIR / fname
        if not dest.exists():
            url = f"{BASE_URL}/{fname}"
            logger.info(f"Downloading {fname} from PRJNA774299 repository...")
            urllib.request.urlretrieve(url, dest)
        else:
            logger.info(f"Using cached {fname}")


def parse_taxon(taxon_str: str) -> Tuple[str, str]:
    """Return (taxon_label, tax_rank) distinguishing resolved Genus from higher-rank fallbacks."""
    if not isinstance(taxon_str, str) or not taxon_str.strip():
        return "Unclassified_Bacteria", "Higher_Rank_Fallback"
    parts = [p.strip() for p in taxon_str.split(";")]

    for p in parts:
        m = re.match(r"^(?:g__|D_5__)(.+)$", p)
        if m:
            val = m.group(1).strip()
            if val and val.lower() not in {"uncultured", "unidentified", "metagenome", "ambiguous_taxa"}:
                # SILVA sometimes places family (-aceae) or order (-ales) labels in the genus slot
                if val.lower().endswith(("aceae", "ales", "bacteria")):
                    return val, "Higher_Rank_Fallback"
                return val, "Genus"

    for prefix, tag in [("f__", "f:"), ("D_4__", "f:"), ("o__", "o:"), ("D_3__", "o:")]:
        for p in parts:
            if p.startswith(prefix):
                val = p[len(prefix):].strip()
                if val and val.lower() not in {"uncultured", "unidentified", "ambiguous_taxa"}:
                    return f"Unclassified_{tag}{val}", "Higher_Rank_Fallback"

    return "Unclassified_Bacteria", "Higher_Rank_Fallback"


def process_and_verify() -> bool:
    download_if_missing()

    meta_raw = pd.read_csv(RAW_DIR / RAW_FILES["metadata"], sep="\t")
    ft_raw = pd.read_csv(RAW_DIR / RAW_FILES["feature_table"], sep="\t", index_col=0)
    tax_raw = pd.read_csv(RAW_DIR / RAW_FILES["taxonomy"], sep="\t")

    id_col = tax_raw.columns[0]
    tax_col = tax_raw.columns[1]
    parsed = tax_raw[tax_col].map(parse_taxon)
    tax_map = pd.DataFrame({
        "asv_id": tax_raw[id_col].values,
        "taxon": [p[0] for p in parsed],
        "tax_rank": [p[1] for p in parsed],
    })
    asv_to_taxon = tax_map.set_index("asv_id")["taxon"]
    taxon_to_rank = tax_map.drop_duplicates("taxon").set_index("taxon")["tax_rank"]

    meta_saliva = meta_raw[meta_raw["sample_type"] == "Saliva"].copy()
    shared_ids = [sid for sid in meta_saliva["sample-id"] if sid in ft_raw.columns]
    meta_saliva = meta_saliva.set_index("sample-id").loc[shared_ids].reset_index()
    ft_saliva = ft_raw[shared_ids].copy()

    meta_saliva["read_depth"] = ft_saliva.sum(axis=0).values.astype(int)
    meta_saliva["label"] = (meta_saliva["health_condition"] == "Periodontitis").astype(int)
    meta_saliva["smoking_binary"] = (meta_saliva["Smoking"] == "Current").astype(int)

    n_pre_qc = len(meta_saliva)
    unique_biosamples = meta_saliva["BioSample"].nunique()
    meta_qc = meta_saliva[meta_saliva["read_depth"] >= MIN_READ_DEPTH].copy().reset_index(drop=True)
    ft_qc = ft_saliva[meta_qc["sample-id"]].copy()

    ft_qc["Taxon"] = ft_qc.index.map(asv_to_taxon).fillna("Unclassified_Bacteria")
    genus_counts = ft_qc.groupby("Taxon").sum().T
    genus_counts = genus_counts.loc[meta_qc["sample-id"]]
    genus_counts = genus_counts.loc[:, genus_counts.sum(axis=0) > 0]

    ranks_df = pd.DataFrame({
        "genus": genus_counts.columns,
        "tax_rank": [taxon_to_rank.get(t, "Higher_Rank_Fallback") for t in genus_counts.columns],
    })
    n_true_genus = int((ranks_df["tax_rank"] == "Genus").sum())
    n_fallback = int((ranks_df["tax_rank"] != "Genus").sum())

    d_healthy = meta_qc.loc[meta_qc["label"] == 0, "read_depth"]
    d_perio = meta_qc.loc[meta_qc["label"] == 1, "read_depth"]
    _, depth_p = stats.mannwhitneyu(d_healthy, d_perio, alternative="two-sided")
    _, smoke_p = stats.fisher_exact(pd.crosstab(meta_qc["smoking_binary"], meta_qc["label"]))
    _, run_p = stats.fisher_exact(pd.crosstab(meta_qc["Run_number"], meta_qc["label"]))

    lines = ["", "=" * 74, "        PRJNA774299 ORAL MICROBIOME DATA & CONFOUNDER AUDIT", "=" * 74]
    all_passed = True

    def check(name: str, condition: bool, detail: str) -> None:
        nonlocal all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        lines.append(f"[{status}] {name:<28} | {detail}")

    check("Mock controls removed", len(meta_saliva) == 124, f"Retained {len(meta_saliva)}/130 human saliva samples")
    check("Unique subjects (BioSample)", unique_biosamples == n_pre_qc, f"{unique_biosamples} unique BioSamples (0 repeat visits)")
    check("Depth QC (>=10k reads)", len(meta_qc) == 122, f"Dropped {n_pre_qc - len(meta_qc)} low-depth outliers; kept n={len(meta_qc)}")
    check("Non-negative integer counts", bool((genus_counts.values >= 0).all()) and not genus_counts.isna().any().any(), f"{genus_counts.shape[0]} samples x {genus_counts.shape[1]} taxa ({n_true_genus} Genus, {n_fallback} Higher-Rank)")
    check("Class balance", int((meta_qc["label"] == 0).sum()) == 49 and int((meta_qc["label"] == 1).sum()) == 73, f"Healthy={(meta_qc['label']==0).sum()}, Periodontitis={(meta_qc['label']==1).sum()}")
    check("Both sequencing runs present", meta_qc["Run_number"].nunique() == 2, f"Run 1 n={(meta_qc['Run_number']==1).sum()}, Run 2 n={(meta_qc['Run_number']==2).sum()} (Fisher p={run_p:.3f})")

    lines.extend([
        "",
        "--- Confounder Audit (Reported for Downstream Adjustment) ---",
        f"  Sequencing depth (Healthy vs Perio): median {int(d_healthy.median()):,} vs {int(d_perio.median()):,} (Mann-Whitney p={depth_p:.3f})",
        f"  Smoking x Periodontitis            : Current smokers {int(meta_qc.loc[meta_qc['label']==1, 'smoking_binary'].sum())}/73 Perio vs {int(meta_qc.loc[meta_qc['label']==0, 'smoking_binary'].sum())}/49 Healthy (Fisher p={smoke_p:.4f})",
        f"  Top 5 most abundant taxa           : " + ", ".join(genus_counts.sum(axis=0).nlargest(5).index.tolist()),
        "=" * 74,
        "OVERALL STATUS: " + ("ALL GATES PASSED" if all_passed else "FAILED"),
        "=" * 74,
    ])
    logger.info("\n".join(lines))

    if not all_passed:
        logger.error("Microbiome data integrity verification failed. Halting.")
        return False

    keep_cols = [
        "sample-id", "BioSample", "health_condition", "label", "Periodontitis_severity",
        "Smoking", "smoking_binary", "Run_number", "AGE", "sex",
        "PPD_total", "CAL_total", "BOP_total", "PI", "teeth", "read_depth",
    ]
    keep_cols = [c for c in keep_cols if c in meta_qc.columns]
    meta_qc[keep_cols].to_csv(PROC_DIR / "metadata.csv", index=False)
    genus_counts.to_csv(PROC_DIR / "genus_counts.csv")
    ranks_df.to_csv(PROC_DIR / "taxa_ranks.csv", index=False)
    logger.info(f"Saved processed counts, taxa ranks, and metadata to {PROC_DIR}")
    return True


if __name__ == "__main__":
    if not process_and_verify():
        sys.exit(1)