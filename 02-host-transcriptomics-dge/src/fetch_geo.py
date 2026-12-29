"""
Automated NCBI GEO Ingestion, Probe-to-Gene Mapping, and Patient-ID Parsing.

Outputs:
    - data/processed/{GSE10334,GSE16134,GSE23586}_expression.csv
    - data/processed/{GSE10334,GSE16134,GSE23586}_metadata.csv (with patient_id & label)
"""

import re
import sys
from typing import Dict, Tuple

import GEOparse
import numpy as np
import pandas as pd

from config import PROC_DIR, RAW_DIR, setup_logger

logger = setup_logger("fetch_geo")

COHORTS = {
    "GSE10334": {"expected_n": 247, "expected_patients": 90, "role": "Discovery (Train/CV)"},
    "GSE16134": {"expected_n": 310, "expected_patients": 120, "role": "Expanded Cohort (Pre-Dedup)"},
    "GSE23586": {"expected_n": 6, "expected_patients": 3, "role": "Independent Cross-Lab Test"},
}


def extract_label(gsm) -> int:
    """Map GEO sample metadata to 0 (Healthy) or 1 (Periodontitis)."""
    fields = (
        gsm.metadata.get("characteristics_ch1", [])
        + gsm.metadata.get("source_name_ch1", [])
        + gsm.metadata.get("title", [])
    )
    text = " ".join(fields).lower()
    if "healthy" in text or "unaffected" in text or "normal" in text:
        return 0
    if "diseased" in text or "periodontitis" in text or "affected" in text:
        return 1
    return -1


def extract_patient_id(gsm, gse_id: str, gsm_id: str) -> str:
    """Extract canonical patient ID from GEO title, source_name, or characteristics."""
    fields = (
        gsm.metadata.get("title", [])
        + gsm.metadata.get("source_name_ch1", [])
        + gsm.metadata.get("characteristics_ch1", [])
    )
    text = " ".join(fields)
    if gse_id == "GSE23586":
        match = re.search(r"CP(\d+)", text, re.IGNORECASE) or re.search(
            r"patients?\s*(\d+)", text, re.IGNORECASE
        )
        if match:
            return f"GSE23586_P{int(match.group(1))}"
    else:
        match = re.search(r"patients?\s*(\d+)", text, re.IGNORECASE)
        if match:
            return f"P{int(match.group(1))}"
    return f"{gse_id}_{gsm_id}"


def process_cohort(gse_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    logger.info(f"Loading {gse_id} from NCBI GEO / local cache...")
    gse = GEOparse.get_GEO(geo=gse_id, destdir=str(RAW_DIR), silent=True)

    rows = []
    for gsm_id, gsm in gse.gsms.items():
        rows.append({
            "sample_id": gsm_id,
            "patient_id": extract_patient_id(gsm, gse_id, gsm_id),
            "label": extract_label(gsm),
        })
    meta = pd.DataFrame(rows)

    expr = gse.pivot_samples("VALUE").apply(pd.to_numeric, errors="coerce")

    gpl = list(gse.gpls.values())[0]
    annot = gpl.table[["ID", "Gene Symbol"]].dropna().copy()
    annot["Gene Symbol"] = annot["Gene Symbol"].astype(str).str.strip()
    annot = annot[(annot["Gene Symbol"] != "") & (~annot["Gene Symbol"].str.contains("///"))]

    expr = expr.loc[expr.index.isin(annot["ID"])].copy()
    probe_to_gene = annot.set_index("ID")["Gene Symbol"]
    expr["Gene"] = expr.index.map(probe_to_gene)
    gene_expr = expr.groupby("Gene").median()

    # Standard NCBI GEO2R log2 check
    qx = np.nanpercentile(gene_expr.values, [0, 25, 50, 75, 99, 100])
    needs_log = (qx[4] > 100) or (qx[5] - qx[0] > 50 and qx[1] > 0)
    if needs_log:
        gene_expr = np.log2(np.clip(gene_expr, a_min=0, a_max=None) + 1.0)
        scale_note = "Applied log2(x + 1)"
    else:
        scale_note = "Already log2-scaled"

    gene_expr = gene_expr.T.loc[meta["sample_id"]]
    return gene_expr, meta, gpl.name, scale_note


def run_verification(results: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, str, str]]):
    lines = ["", "=" * 68, "           DATA INTEGRITY & PATIENT-ID VERIFICATION REPORT", "=" * 68]
    all_passed = True

    def check(name: str, condition: bool, detail: str) -> None:
        nonlocal all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        lines.append(f"[{status}] {name:<28} | {detail}")

    for gse_id, info in COHORTS.items():
        X, meta, gpl_name, scale_note = results[gse_id]
        n_samples, _ = X.shape
        n_patients = meta["patient_id"].nunique()
        n_healthy = int((meta["label"] == 0).sum())
        n_disease = int((meta["label"] == 1).sum())
        n_unknown = int((meta["label"] == -1).sum())
        n_missing = int(X.isna().sum().sum() + np.isinf(X.values).sum())
        val_min, val_max = float(X.values.min()), float(X.values.max())

        lines.append(f"\n--- {gse_id} ({info['role']}) ---")
        check("Platform", gpl_name == "GPL570", f"Found {gpl_name}")
        check("Sample count", n_samples == info["expected_n"], f"{n_samples} (expected {info['expected_n']})")
        check("Unique patients", n_patients == info["expected_patients"], f"{n_patients} (expected {info['expected_patients']})")
        check("Labels parsed", n_unknown == 0, f"Healthy={n_healthy}, Periodontitis={n_disease}, Unknown={n_unknown}")
        check("No NaN / Inf values", n_missing == 0, f"{n_missing} invalid entries")
        check("Log2 scale range", val_max < 25, f"{scale_note} (min={val_min:.2f}, max={val_max:.2f})")

    shared_genes = results["GSE10334"][0].columns
    for gse_id in COHORTS:
        shared_genes = shared_genes.intersection(results[gse_id][0].columns)

    p_train = set(results["GSE10334"][1]["patient_id"])
    p_16134 = set(results["GSE16134"][1]["patient_id"])
    shared_patients = p_train.intersection(p_16134)

    lines.append("\n--- Cross-Cohort Patient & Gene Audit ---")
    check("Shared gene vocabulary", len(shared_genes) > 15000, f"{len(shared_genes)} genes aligned across 3 cohorts")
    check(
        "GSE10334/GSE16134 overlap",
        len(shared_patients) == 90,
        f"{len(shared_patients)} shared patients detected (will be excluded from holdout)",
    )
    lines.extend(["=" * 68, "OVERALL STATUS: " + ("ALL GATES PASSED" if all_passed else "FAILED"), "=" * 68])
    logger.info("\n".join(lines))
    return all_passed, shared_genes


if __name__ == "__main__":
    results = {gse_id: process_cohort(gse_id) for gse_id in COHORTS}
    passed, shared_genes = run_verification(results)

    if passed:
        for gse_id in COHORTS:
            X, meta, _, _ = results[gse_id]
            X[shared_genes].to_csv(PROC_DIR / f"{gse_id}_expression.csv")
            meta.to_csv(PROC_DIR / f"{gse_id}_metadata.csv", index=False)
        logger.info(f"Saved all 3 aligned cohorts with patient IDs to: {PROC_DIR}")
    else:
        logger.error("Data integrity verification failed. Halting pipeline.")
        sys.exit(1)