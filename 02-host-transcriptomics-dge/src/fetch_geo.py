from pathlib import Path
import GEOparse
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

COHORTS = {
    "GSE10334": {"expected_n": 247, "role": "Discovery (Train/CV)"},
    "GSE16134": {"expected_n": 310, "role": "Same-Center Holdout (Pre-Dedup)"},
    "GSE23586": {"expected_n": 6, "role": "Independent Cross-Lab External Test"},
}


def extract_label(gsm):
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


def process_cohort(gse_id):
    print(f"\nLoading {gse_id} from NCBI GEO / local cache...")
    gse = GEOparse.get_GEO(geo=gse_id, destdir=str(RAW_DIR), silent=True)

    labels = {gsm_id: extract_label(gsm) for gsm_id, gsm in gse.gsms.items()}
    meta = pd.DataFrame({"sample_id": list(labels.keys()), "label": list(labels.values())})

    expr = gse.pivot_samples("VALUE").apply(pd.to_numeric, errors="coerce")

    gpl = list(gse.gpls.values())[0]
    annot = gpl.table[["ID", "Gene Symbol"]].dropna().copy()
    annot["Gene Symbol"] = annot["Gene Symbol"].astype(str).str.strip()
    annot = annot[(annot["Gene Symbol"] != "") & (~annot["Gene Symbol"].str.contains("///"))]

    expr = expr.loc[expr.index.isin(annot["ID"])].copy()
    probe_to_gene = annot.set_index("ID")["Gene Symbol"]
    expr["Gene"] = expr.index.map(probe_to_gene)
    gene_expr = expr.groupby("Gene").median()

    # Auto-check if log2 transform is needed (standard NCBI GEO2R rule)
    qx = np.nanpercentile(gene_expr.values, [0, 25, 50, 75, 99, 100])
    needs_log = (qx[4] > 100) or (qx[5] - qx[0] > 50 and qx[1] > 0)
    if needs_log:
        gene_expr = np.log2(np.clip(gene_expr, a_min=0, a_max=None) + 1.0)
        scale_note = "Applied log2(x + 1)"
    else:
        scale_note = "Already log2-scaled"

    gene_expr = gene_expr.T.loc[meta["sample_id"]]
    return gene_expr, meta, gpl.name, scale_note


def run_verification(results):
    print("\n" + "=" * 60)
    print("           DATA INTEGRITY VERIFICATION REPORT")
    print("=" * 60)
    all_passed = True

    def check(name, condition, detail):
        nonlocal all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        print(f"[{status}] {name:<28} | {detail}")

    for gse_id, info in COHORTS.items():
        X, meta, gpl_name, scale_note = results[gse_id]
        n_samples, n_genes = X.shape
        n_healthy = int((meta["label"] == 0).sum())
        n_disease = int((meta["label"] == 1).sum())
        n_unknown = int((meta["label"] == -1).sum())
        n_missing = int(X.isna().sum().sum() + np.isinf(X.values).sum())
        val_min, val_max = float(X.values.min()), float(X.values.max())

        print(f"\n--- {gse_id} ({info['role']}) ---")
        check("Platform", gpl_name == "GPL570", f"Found {gpl_name}")
        check("Sample count", n_samples == info["expected_n"], f"{n_samples} (expected {info['expected_n']})")
        check("Labels parsed", n_unknown == 0, f"Healthy={n_healthy}, Periodontitis={n_disease}, Unknown={n_unknown}")
        check("No NaN / Inf values", n_missing == 0, f"{n_missing} invalid entries")
        check("Log2 scale range", val_max < 25, f"{scale_note} (min={val_min:.2f}, max={val_max:.2f})")
        check("Gene count", n_genes > 15000, f"{n_genes} unique genes")

    # Align shared genes across all 3 cohorts
    shared_genes = results["GSE10334"][0].columns
    all_ids = []
    for gse_id in COHORTS:
        shared_genes = shared_genes.intersection(results[gse_id][0].columns)
        all_ids.extend(results[gse_id][1]["sample_id"].tolist())

    print("\n--- Cross-Cohort Alignment ---")
    check("Zero GSM ID overlap", len(all_ids) == len(set(all_ids)), f"{len(all_ids)} total samples, all unique IDs")
    check("Shared gene vocabulary", len(shared_genes) > 15000, f"{len(shared_genes)} genes aligned across 3 cohorts")

    print("=" * 60)
    print("OVERALL STATUS:", "ALL GATES PASSED" if all_passed else "FAILED - DO NOT PROCEED")
    print("=" * 60)
    return all_passed, shared_genes


if __name__ == "__main__":
    results = {gse_id: process_cohort(gse_id) for gse_id in COHORTS}
    passed, shared_genes = run_verification(results)

    if passed:
        for gse_id in COHORTS:
            X, meta, _, _ = results[gse_id]
            X[shared_genes].to_csv(PROC_DIR / f"{gse_id}_expression.csv")
            meta.to_csv(PROC_DIR / f"{gse_id}_metadata.csv", index=False)
        print(f"\nSaved all 3 aligned cohorts to: {PROC_DIR}")