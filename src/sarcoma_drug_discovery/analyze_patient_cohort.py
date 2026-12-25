"""Phase 3B: TCGA-SARC real patient cohort translation, survival, and TME analysis."""

from __future__ import annotations

import json
import logging
import re
import tarfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.analyze_confounders import fit_ols_hc3_batch, load_omics_gene_matrix
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import _deduplicate_models

logger = logging.getLogger(__name__)

PRIMARY_PATHWAY_SIGNATURES: dict[str, list[str]] = {
    "selenocysteine_biosynthesis": [
        "PSTK", "SEPSECS", "SEPHS2", "EEFSEC", "SECISBP2", "SCLY", "TRIT1",
    ],
    "seleno_core": [
        "PSTK", "SEPSECS", "EEFSEC", "SECISBP2", "TXNRD1", "GPX4",
    ],
    "gpx4_ferroptosis_defense": [
        "GPX4", "SLC7A11", "GCLC", "GCLM", "GSS", "GSR", "AIFM2", "DHODH", "GCH1", "NFE2L2",
    ],
    "fes_cluster_biogenesis": [
        "FXN", "GLRX3", "NFS1", "ISCU", "LYRM4", "CIAO1", "CIAO2B", "MMS19", "NUBP1", "ABCB7",
    ],
    "emc_complex": [
        "EMC1", "EMC2", "EMC3", "EMC4", "EMC6", "EMC7", "EMC8", "EMC10", "MMGT1",
    ],
    "mesenchymal_emt": [
        "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "TWIST2", "VIM", "FN1",
    ],
    "gpx4_single_gene": ["GPX4"],
    "slfn11_single_gene": ["SLFN11"],
    "emc2_single_gene": ["EMC2"],
    "mmgt1_single_gene": ["MMGT1"],
}

TME_PROXY_SIGNATURES: dict[str, list[str]] = {
    "immune_t_cell_cytolytic": [
        "CD3D", "CD3E", "CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "IFNG",
    ],
    "immune_macrophage_myeloid": [
        "CD68", "CD163", "CSF1R", "ITGAM", "MARCO", "MRC1",
    ],
    "immune_ifng_response": [
        "IFNG", "STAT1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA",
    ],
    "stromal_caf_ecm": [
        "FAP", "COL1A1", "COL1A2", "COL3A1", "ACTA2", "PDGFRB", "POSTN", "DCN",
    ],
    "immune_composite": [
        "CD3D", "CD8A", "PTPRC", "CD68", "CD163", "HLA-DRA", "STAT1", "CXCL9", "GZMA", "PRF1",
    ],
}

PATHWAY_OUT_COLS: list[str] = [
    "signature",
    "signature_group",
    "subtype",
    "n_patients",
    "n_genes_present",
    "n_genes_total",
    "mean_z",
    "sd_z",
    "median_z",
    "mean_log2_expr",
    "diff_vs_rest_z",
    "ci95_low",
    "ci95_high",
    "welch_p_vs_rest",
    "mwu_p_vs_rest",
    "panel_bh_fdr_vs_rest",
    "kw_stat_across_subtypes",
    "kw_p_across_subtypes",
    "kw_panel_bh_fdr",
    "fdr_scope",
]

SURVIVAL_OUT_COLS: list[str] = [
    "endpoint",
    "signature",
    "signature_group",
    "status",
    "n_patients",
    "n_events",
    "km_n_high",
    "km_events_high",
    "km_median_months_high",
    "km_n_low",
    "km_events_low",
    "km_median_months_low",
    "logrank_chi2",
    "logrank_p",
    "panel_bh_fdr_logrank",
    "uni_hr",
    "uni_ci95_low",
    "uni_ci95_high",
    "uni_p",
    "panel_bh_fdr_uni",
    "adj_n",
    "adj_events",
    "adj_covariates",
    "adj_hr",
    "adj_ci95_low",
    "adj_ci95_high",
    "adj_p",
    "panel_bh_fdr_adj",
    "tme_adj_hr",
    "tme_adj_ci95_low",
    "tme_adj_ci95_high",
    "tme_adj_p",
    "panel_bh_fdr_tme_adj",
    "ph_schoenfeld_rho",
    "ph_schoenfeld_p",
    "ph_assumption_ok",
    "fdr_scope",
]

TME_CORR_OUT_COLS: list[str] = [
    "primary_signature",
    "tme_or_confounder",
    "n_patients",
    "spearman_rho",
    "ci95_low",
    "ci95_high",
    "spearman_p",
    "panel_bh_fdr_spearman",
    "subtype_adj_beta",
    "subtype_adj_se",
    "subtype_adj_p",
    "panel_bh_fdr_subtype_adj",
    "fdr_scope",
]

_PEDIATRIC_COVERAGE_NOTE = (
    "TCGA-SARC covers adult soft-tissue sarcomas only (LMS, DDLPS, UPS, MFS, SS, MPNST). "
    "Pediatric/AYA entities such as Ewing sarcoma, rhabdomyosarcoma, and osteosarcoma are NOT covered."
)
_BULK_PURITY_LIMITATION_NOTE = (
    "TCGA-SARC RNA-seq is bulk tumor tissue mixing neoplastic cells with immune and stromal cells. "
    "Signature expression and survival associations can be confounded by tumor purity; "
    "TME proxy adjustments (immune_composite, stromal_caf_ecm) are partial controls only."
)


def build_signature_definitions(config: PipelineConfig) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return (primary_pathway_signatures, tme_proxy_signatures)."""
    prolif = [g.strip().upper() for g in config.statistics.confounders.proliferation_genes if g.strip()]
    primary: dict[str, list[str]] = {}
    for k, genes in PRIMARY_PATHWAY_SIGNATURES.items():
        if k == "mesenchymal_emt":
            primary[k] = list(genes)
            primary["proliferation_score"] = prolif
        else:
            primary[k] = list(genes)
    if "proliferation_score" not in primary:
        primary["proliferation_score"] = prolif
    tme = {k: list(v) for k, v in TME_PROXY_SIGNATURES.items()}
    return primary, tme


def get_patient_cohort_required_genes(config: PipelineConfig) -> list[str]:
    """Return sorted unique HUGO symbols required for Phase 3B scoring."""
    primary, tme = build_signature_definitions(config)
    genes: set[str] = set()
    for grp in (primary, tme):
        for g_list in grp.values():
            for g in g_list:
                gs = str(g).strip().upper()
                if gs:
                    genes.add(gs)
    return sorted(genes)


def _bh_adjust(pvals: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if valid.sum() > 0:
        _, qvals, _, _ = multipletests(arr[valid], method="fdr_bh")
        out[valid] = np.clip(qvals, 0.0, 1.0)
    return out


def _welch_diff_ci95(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return np.nan, np.nan, np.nan, np.nan
    diff = float(np.mean(a) - np.mean(b))
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    se2 = va / a.size + vb / b.size
    if not np.isfinite(se2) or se2 <= 0.0:
        return diff, diff, diff, 1.0 if diff == 0.0 else 0.0
    se = float(np.sqrt(se2))
    denom = (va / a.size) ** 2 / max(a.size - 1, 1) + (vb / b.size) ** 2 / max(b.size - 1, 1)
    df = float((se2 ** 2) / denom) if denom > 0 else float(a.size + b.size - 2)
    t_crit = float(stats.t.ppf(0.975, df))
    res = stats.ttest_ind(a, b, equal_var=False)
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else np.nan
    return diff, diff - t_crit * se, diff + t_crit * se, pval


def _safe_mwu(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return np.nan
    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        return 1.0
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(res.pvalue) if np.isfinite(res.pvalue) else np.nan


def _spearman_fisher_ci95(x: np.ndarray, y: np.ndarray) -> tuple[int, float, float, float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = int(xv.size)
    if n < 4 or np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return n, np.nan, np.nan, np.nan, np.nan
    res = stats.spearmanr(xv, yv)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not np.isfinite(rho):
        return n, np.nan, np.nan, np.nan, np.nan
    rho_clip = float(np.clip(rho, -0.999999, 0.999999))
    z = float(np.arctanh(rho_clip))
    se = 1.0 / np.sqrt(max(n - 3, 1))
    lo = float(np.tanh(z - 1.959963984540054 * se))
    hi = float(np.tanh(z + 1.959963984540054 * se))
    return n, rho, lo, hi, pval


def _parse_survival_status(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    text = str(val).strip().upper()
    if not text or text in {"NAN", "NONE", "NA", "[NOT AVAILABLE]", "UNKNOWN"}:
        return np.nan
    if text.startswith("1:") or text in {"1", "DECEASED", "PROGRESSION", "RECURRED", "RECURRED/PROGRESSED"}:
        return 1.0
    if text.startswith("0:") or text in {"0", "LIVING", "CENSORED", "DISEASEFREE", "DISEASE FREE"}:
        return 0.0
    return np.nan


def _harmonize_subtype(
    cancer_type_detailed: object,
    oncotree_code: object,
    patient_subtype: object,
) -> tuple[str, str]:
    """Return (harmonized_code, raw_detail_label) preferring finer sample histology."""
    detail = "" if pd.isna(cancer_type_detailed) else str(cancer_type_detailed).strip()
    onco = "" if pd.isna(oncotree_code) else str(oncotree_code).strip().upper()
    psub = "" if pd.isna(patient_subtype) else str(patient_subtype).strip()

    raw_label = detail or psub or onco or "Unknown"
    dl = detail.lower()
    pl = psub.lower()

    if "leiomyosarcoma" in dl or onco == "LMS":
        return "LMS", raw_label
    if "dedifferentiated liposarcoma" in dl or onco in {"DDLS", "DDLPS"}:
        return "DDLPS", raw_label
    if "myxofibrosarcoma" in dl or onco == "MFS":
        return "MFS", raw_label
    if "undifferentiated pleomorphic" in dl or "mfh" in dl or onco in {"MFH", "UPS"}:
        return "UPS", raw_label
    if "synovial sarcoma" in dl or onco in {"SYNS", "SS"}:
        return "SS", raw_label
    if "peripheral nerve sheath" in dl or "mpnst" in dl or onco == "MPNST":
        return "MPNST", raw_label
    if "desmoid" in dl or "fibromatosis" in dl or onco == "DES":
        return "Desmoid", raw_label
    if "liposarcoma" in dl or "ddlps" in pl:
        return "DDLPS", raw_label
    if "lms" in pl:
        return "LMS", raw_label
    if "mfs/ups" in pl:
        return "MFS/UPS", raw_label
    if psub:
        return psub.removeprefix("SARC_"), raw_label
    return "Other", raw_label


def _is_normal_sample(sample_id: str, sample_type: object) -> bool:
    st = "" if pd.isna(sample_type) else str(sample_type).strip().lower()
    if "normal" in st:
        return True
    parts = sample_id.split("-")
    if len(parts) >= 4:
        code = "".join(ch for ch in parts[3][:2] if ch.isdigit())
        if code and int(code) >= 10:
            return True
    return False


def _is_primary_sample(sample_id: str, sample_type: object) -> bool:
    st = "" if pd.isna(sample_type) else str(sample_type).strip().lower()
    if "primary" in st:
        return True
    parts = sample_id.split("-")
    if len(parts) >= 4 and parts[3].startswith("01"):
        return True
    return False


def _read_cbioportal_tsv(fh: Any) -> pd.DataFrame:
    df = pd.read_csv(fh, sep="\t", comment="#", low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_member_in_tar(tf: tarfile.TarFile, target_name: str) -> tarfile.TarInfo | None:
    target_lower = target_name.lower()
    for m in tf.getmembers():
        if m.isfile() and Path(m.name).name.lower() == target_lower:
            return m
    return None


def load_tcga_sarc_bundle(
    path: Path,
    exclude_primary_diseases: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load TCGA-SARC clinical + RNA-seq data from a cBioPortal `.tar.gz` or directory.

    Returns (patient_clinical_df[indexed by PATIENT_ID], expr_log2_df[PATIENT_ID x HUGO_SYMBOL], meta).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TCGA-SARC bundle not found: {path}")

    members_used: dict[str, str] = {}
    if path.is_dir():
        def _load_dir(fname: str) -> pd.DataFrame:
            cand = sorted(p for p in path.rglob(fname) if p.is_file())
            if not cand:
                raise FileNotFoundError(f"Required file '{fname}' not found under {path}")
            members_used[fname] = str(cand[0].relative_to(path))
            with cand[0].open("rb") as fh:
                return _read_cbioportal_tsv(fh)

        pat_raw = _load_dir("data_clinical_patient.txt")
        smp_raw = _load_dir("data_clinical_sample.txt")
        expr_raw = _load_dir("data_mrna_seq_v2_rsem.txt")
    else:
        with tarfile.open(path, "r:*") as tf:
            def _load_tar(fname: str) -> pd.DataFrame:
                m = _find_member_in_tar(tf, fname)
                if m is None:
                    raise FileNotFoundError(f"Required file '{fname}' not found in archive {path}")
                members_used[fname] = m.name
                extracted = tf.extractfile(m)
                if extracted is None:
                    raise FileNotFoundError(f"Unable to extract '{m.name}' from {path}")
                return _read_cbioportal_tsv(extracted)

            pat_raw = _load_tar("data_clinical_patient.txt")
            smp_raw = _load_tar("data_clinical_sample.txt")
            expr_raw = _load_tar("data_mrna_seq_v2_rsem.txt")

    pat_raw.columns = [c.upper() for c in pat_raw.columns]
    smp_raw.columns = [c.upper() for c in smp_raw.columns]

    if "PATIENT_ID" not in pat_raw.columns:
        raise ValueError("data_clinical_patient.txt missing PATIENT_ID column")
    pat_raw["PATIENT_ID"] = pat_raw["PATIENT_ID"].astype(str).str.strip()
    pat_raw = pat_raw[pat_raw["PATIENT_ID"] != ""].drop_duplicates(subset=["PATIENT_ID"], keep="first")

    if "SAMPLE_ID" not in smp_raw.columns:
        raise ValueError("data_clinical_sample.txt missing SAMPLE_ID column")
    smp_raw["SAMPLE_ID"] = smp_raw["SAMPLE_ID"].astype(str).str.strip()
    if "PATIENT_ID" not in smp_raw.columns:
        smp_raw["PATIENT_ID"] = smp_raw["SAMPLE_ID"].str.slice(0, 12)
    else:
        smp_raw["PATIENT_ID"] = smp_raw["PATIENT_ID"].astype(str).str.strip()

    # Expression matrix: Hugo_Symbol [, Entrez_Gene_Id] x SampleIDs
    expr_cols_upper = {c.upper(): c for c in expr_raw.columns}
    hugo_col = expr_cols_upper.get("HUGO_SYMBOL")
    if hugo_col is None:
        raise ValueError("data_mrna_seq_v2_rsem.txt missing Hugo_Symbol column")
    drop_meta_cols = {hugo_col}
    for opt in ("ENTREZ_GENE_ID", "DESCRIPTION"):
        if opt in expr_cols_upper:
            drop_meta_cols.add(expr_cols_upper[opt])
    sample_cols = [c for c in expr_raw.columns if c not in drop_meta_cols]

    symbols = expr_raw[hugo_col].fillna("").astype(str).str.strip().str.upper()
    valid_sym = (symbols != "") & (~symbols.isin({"NAN", "NONE"}))
    expr_num = expr_raw.loc[valid_sym, sample_cols].apply(pd.to_numeric, errors="coerce")
    expr_num.columns = [str(c).strip() for c in expr_num.columns]
    expr_num.index = symbols.loc[valid_sym].values
    # Collapse duplicate gene symbols by median across rows.
    expr_gene_x_sample = expr_num.groupby(level=0).median()
    expr_sample_x_gene = expr_gene_x_sample.transpose()
    expr_sample_x_gene.index = expr_sample_x_gene.index.astype(str).str.strip()

    vals_arr = expr_sample_x_gene.to_numpy(dtype=np.float64)
    finite_vals = vals_arr[np.isfinite(vals_arr)]
    if finite_vals.size > 0 and float(np.nanmax(finite_vals)) > 50.0 and float(np.nanmin(finite_vals)) >= 0.0:
        expr_log2 = pd.DataFrame(
            np.log2(np.clip(vals_arr, 0.0, None) + 1.0),
            index=expr_sample_x_gene.index,
            columns=expr_sample_x_gene.columns,
        )
        expr_transform = "log2(clip(RSEM, 0) + 1)"
    else:
        expr_log2 = expr_sample_x_gene.copy()
        expr_transform = "as_provided (already log-scaled or bounded)"

    # Map samples -> patients, exclude normals, deduplicate to 1 primary tumor per patient.
    smp_map = smp_raw.copy()
    n_samples_raw = int(len(smp_map))
    sample_type_col = "SAMPLE_TYPE" if "SAMPLE_TYPE" in smp_map.columns else None
    is_norm = [
        _is_normal_sample(sid, row[sample_type_col] if sample_type_col else None)
        for sid, (_, row) in zip(smp_map["SAMPLE_ID"], smp_map.iterrows())
    ]
    n_normal_excluded = int(sum(is_norm))
    smp_map = smp_map.loc[~np.array(is_norm, dtype=bool)].copy()

    # Keep only samples present in RNA-seq expression with at least 1 finite value.
    expr_valid_samples = set(expr_log2.index[expr_log2.notna().any(axis=1)])
    smp_map = smp_map[smp_map["SAMPLE_ID"].isin(expr_valid_samples)].copy()
    missing_rate = expr_log2.isna().mean(axis=1).to_dict()
    smp_map["_is_primary"] = [
        0 if _is_primary_sample(sid, row[sample_type_col] if sample_type_col else None) else 1
        for sid, (_, row) in zip(smp_map["SAMPLE_ID"], smp_map.iterrows())
    ]
    smp_map["_missing_rate"] = smp_map["SAMPLE_ID"].map(missing_rate).fillna(1.0)
    smp_map = smp_map.sort_values(
        by=["PATIENT_ID", "_is_primary", "_missing_rate", "SAMPLE_ID"],
        ascending=[True, True, True, True],
    )
    n_dup_samples_removed = int(smp_map["PATIENT_ID"].duplicated(keep="first").sum())
    smp_dedup = smp_map.drop_duplicates(subset=["PATIENT_ID"], keep="first").drop(
        columns=["_is_primary", "_missing_rate"]
    )

    merged = smp_dedup.merge(pat_raw, on="PATIENT_ID", how="left", suffixes=("", "_PAT"))

    # Harmonize subtype labels.
    harm_codes: list[str] = []
    harm_details: list[str] = []
    for _, row in merged.iterrows():
        c, d = _harmonize_subtype(
            row.get("CANCER_TYPE_DETAILED"),
            row.get("ONCOTREE_CODE"),
            row.get("SUBTYPE"),
        )
        harm_codes.append(c)
        harm_details.append(d)
    merged["SUBTYPE_HARMONIZED"] = harm_codes
    merged["HISTOLOGY_DETAIL"] = harm_details

    # Exclude non-sarcoma / benign entities configured in exclude_primary_diseases.
    excl_lower = {str(x).strip().lower() for x in exclude_primary_diseases if str(x).strip()}
    excl_mask = merged["HISTOLOGY_DETAIL"].astype(str).str.strip().str.lower().isin(excl_lower)
    excl_hist_counts = merged.loc[excl_mask, "HISTOLOGY_DETAIL"].value_counts().to_dict()
    n_excluded_hist = int(excl_mask.sum())
    merged = merged.loc[~excl_mask].copy()

    # Align expression matrix to surviving patients (indexed by PATIENT_ID).
    sample_to_patient = dict(zip(merged["SAMPLE_ID"], merged["PATIENT_ID"]))
    expr_pat = expr_log2.loc[list(merged["SAMPLE_ID"])].copy()
    expr_pat.index = [sample_to_patient[s] for s in expr_pat.index]
    expr_pat.index.name = "PATIENT_ID"

    clin_df = merged.set_index("PATIENT_ID")
    clin_df.index.name = "PATIENT_ID"

    # Normalize standard clinical covariates.
    age_col = "AGE" if "AGE" in clin_df.columns else ("DIAGNOSIS_AGE" if "DIAGNOSIS_AGE" in clin_df.columns else None)
    clin_df["AGE_NUM"] = pd.to_numeric(clin_df[age_col], errors="coerce") if age_col else np.nan
    sex_col = "SEX" if "SEX" in clin_df.columns else ("GENDER" if "GENDER" in clin_df.columns else None)
    if sex_col:
        sx = clin_df[sex_col].astype("object").fillna("").astype(str).str.strip().str.lower()
        clin_df["SEX_MALE"] = np.where(sx.isin({"male", "m"}), 1.0, np.where(sx.isin({"female", "f"}), 0.0, np.nan))
    else:
        clin_df["SEX_MALE"] = np.nan

    grade_col = next(
        (c for c in ("GRADE", "TUMOR_GRADE", "NEOPLASM_HISTOLOGIC_GRADE", "FNCLCC_GRADE") if c in clin_df.columns),
        None,
    )
    if grade_col:
        g_raw = clin_df[grade_col].astype("object").fillna("").astype(str).str.strip()
        g_invalid = g_raw.str.lower().isin({"", "nan", "none", "na", "gx", "[not available]", "unknown", "not evaluated"})
        clin_df["GRADE_CAT"] = np.where(g_invalid, "", g_raw)
    else:
        clin_df["GRADE_CAT"] = ""

    meta: dict[str, Any] = {
        "source_file": path.name,
        "members_used": members_used,
        "expression_transform": expr_transform,
        "n_genes_loaded": int(expr_pat.shape[1]),
        "n_patients_clinical_raw": int(len(pat_raw)),
        "n_samples_clinical_raw": n_samples_raw,
        "n_normal_samples_excluded": n_normal_excluded,
        "n_duplicate_samples_removed": n_dup_samples_removed,
        "n_excluded_non_sarcoma_histology": n_excluded_hist,
        "excluded_histologies": {str(k): int(v) for k, v in excl_hist_counts.items()},
        "n_patients_analyzed": int(len(clin_df)),
        "subtype_counts": {str(k): int(v) for k, v in clin_df["SUBTYPE_HARMONIZED"].value_counts().items()},
    }
    return clin_df, expr_pat, meta


def compute_signature_scores(
    expr_log2: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compute standardized per-patient signature z-scores and raw mean log2 expression.

    Returns (z_scores_df, raw_means_df, sig_meta).
    """
    primary, tme = build_signature_definitions(config)
    all_sigs: list[tuple[str, str, list[str]]] = (
        [(k, "primary_pathway", v) for k, v in primary.items()]
        + [(k, "tme_proxy", v) for k, v in tme.items()]
    )

    # Pre-standardize each gene across patients.
    gene_means = expr_log2.mean(axis=0, skipna=True)
    gene_stds = expr_log2.std(axis=0, ddof=1, skipna=True).replace(0.0, np.nan)
    expr_z = (expr_log2 - gene_means) / gene_stds

    z_dict: dict[str, pd.Series] = {}
    raw_dict: dict[str, pd.Series] = {}
    sig_meta: dict[str, dict[str, Any]] = {}
    expr_cols = set(expr_log2.columns)

    for name, grp, genes in all_sigs:
        present = [g.upper() for g in genes if g.upper() in expr_cols]
        sig_meta[name] = {
            "group": grp,
            "n_genes_present": len(present),
            "n_genes_total": len(genes),
            "genes_present": present,
            "genes_missing": [g.upper() for g in genes if g.upper() not in expr_cols],
        }
        if not present:
            z_dict[name] = pd.Series(np.nan, index=expr_log2.index)
            raw_dict[name] = pd.Series(np.nan, index=expr_log2.index)
            continue
        raw_mean = expr_log2[present].mean(axis=1, skipna=True)
        z_mean = expr_z[present].mean(axis=1, skipna=True)
        sd = float(z_mean.std(ddof=1, skipna=True))
        if np.isfinite(sd) and sd > 0.0:
            z_std = (z_mean - float(z_mean.mean(skipna=True))) / sd
        else:
            z_std = pd.Series(np.nan, index=expr_log2.index)
        z_dict[name] = z_std
        raw_dict[name] = raw_mean

    z_df = pd.DataFrame(z_dict, index=expr_log2.index)
    raw_df = pd.DataFrame(raw_dict, index=expr_log2.index)
    return z_df, raw_df, sig_meta


def compute_subtype_pathway_table(
    clin_df: pd.DataFrame,
    z_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    sig_meta: dict[str, dict[str, Any]],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Summarize signature z-scores across TCGA-SARC subtypes with Welch/MWU and KW tests."""
    min_sub = config.statistics.patient_cohort.min_samples_subtype
    sub_series = clin_df["SUBTYPE_HARMONIZED"].astype(str)
    counts = sub_series.value_counts()
    valid_subtypes = [str(s) for s, n in counts.items() if int(n) >= min_sub]
    sub_display = sub_series.where(sub_series.isin(valid_subtypes), "Other")
    if (sub_display == "Other").sum() >= min_sub and "Other" not in valid_subtypes:
        valid_subtypes.append("Other")

    rows: list[dict[str, Any]] = []
    for sig_name, meta in sig_meta.items():
        if meta["n_genes_present"] == 0:
            continue
        zv = pd.to_numeric(z_df[sig_name], errors="coerce")
        rv = pd.to_numeric(raw_df[sig_name], errors="coerce")
        valid_mask = zv.notna()

        # Across-subtype Kruskal-Wallis across valid subtypes with >= min_sub non-null values.
        kw_groups = [
            zv[(sub_display == s) & valid_mask].to_numpy(dtype=np.float64)
            for s in valid_subtypes
        ]
        kw_groups = [g for g in kw_groups if g.size >= min_sub]
        kw_stat = kw_p = np.nan
        if len(kw_groups) >= 2:
            try:
                kr = stats.kruskal(*kw_groups)
                kw_stat = float(kr.statistic) if np.isfinite(kr.statistic) else np.nan
                kw_p = float(kr.pvalue) if np.isfinite(kr.pvalue) else np.nan
            except ValueError:
                kw_stat = kw_p = np.nan

        # All patients row
        all_z = zv[valid_mask].to_numpy(dtype=np.float64)
        all_r = rv[valid_mask].to_numpy(dtype=np.float64)
        rows.append(
            {
                "signature": sig_name,
                "signature_group": meta["group"],
                "subtype": "all_tcga_sarc",
                "n_patients": int(all_z.size),
                "n_genes_present": int(meta["n_genes_present"]),
                "n_genes_total": int(meta["n_genes_total"]),
                "mean_z": float(np.mean(all_z)) if all_z.size else np.nan,
                "sd_z": float(np.std(all_z, ddof=1)) if all_z.size > 1 else np.nan,
                "median_z": float(np.median(all_z)) if all_z.size else np.nan,
                "mean_log2_expr": float(np.nanmean(all_r)) if all_r.size else np.nan,
                "diff_vs_rest_z": np.nan,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "welch_p_vs_rest": np.nan,
                "mwu_p_vs_rest": np.nan,
                "panel_bh_fdr_vs_rest": np.nan,
                "kw_stat_across_subtypes": kw_stat,
                "kw_p_across_subtypes": kw_p,
                "kw_panel_bh_fdr": np.nan,
                "fdr_scope": "",
            }
        )

        # Per-subtype vs rest
        for s in valid_subtypes:
            in_m = (sub_display == s) & valid_mask
            out_m = (sub_display != s) & valid_mask
            sz = zv[in_m].to_numpy(dtype=np.float64)
            sr = rv[in_m].to_numpy(dtype=np.float64)
            rz = zv[out_m].to_numpy(dtype=np.float64)
            diff, lo, hi, wp = _welch_diff_ci95(sz, rz)
            mwu_p = _safe_mwu(sz, rz)
            rows.append(
                {
                    "signature": sig_name,
                    "signature_group": meta["group"],
                    "subtype": s,
                    "n_patients": int(sz.size),
                    "n_genes_present": int(meta["n_genes_present"]),
                    "n_genes_total": int(meta["n_genes_total"]),
                    "mean_z": float(np.mean(sz)) if sz.size else np.nan,
                    "sd_z": float(np.std(sz, ddof=1)) if sz.size > 1 else np.nan,
                    "median_z": float(np.median(sz)) if sz.size else np.nan,
                    "mean_log2_expr": float(np.nanmean(sr)) if sr.size else np.nan,
                    "diff_vs_rest_z": diff,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "welch_p_vs_rest": wp,
                    "mwu_p_vs_rest": mwu_p,
                    "panel_bh_fdr_vs_rest": np.nan,
                    "kw_stat_across_subtypes": kw_stat,
                    "kw_p_across_subtypes": kw_p,
                    "kw_panel_bh_fdr": np.nan,
                    "fdr_scope": "",
                }
            )

    df = pd.DataFrame(rows, columns=PATHWAY_OUT_COLS)
    if df.empty:
        return df

    # BH-FDR for KW p-values per signature_group (one test per signature).
    for grp in df["signature_group"].unique():
        mask_all = (df["signature_group"] == grp) & (df["subtype"] == "all_tcga_sarc")
        q_kw = _bh_adjust(df.loc[mask_all, "kw_p_across_subtypes"].to_numpy(dtype=np.float64))
        df.loc[mask_all, "kw_panel_bh_fdr"] = q_kw
        sig_to_q = dict(zip(df.loc[mask_all, "signature"], q_kw))
        grp_mask = df["signature_group"] == grp
        df.loc[grp_mask, "kw_panel_bh_fdr"] = df.loc[grp_mask, "signature"].map(sig_to_q)

        # BH-FDR for subtype-vs-rest Welch p across all (signature, subtype) tests in group.
        mask_sub = (df["signature_group"] == grp) & (df["subtype"] != "all_tcga_sarc")
        k_sub = int(mask_sub.sum())
        if k_sub > 0:
            df.loc[mask_sub, "panel_bh_fdr_vs_rest"] = _bh_adjust(
                df.loc[mask_sub, "welch_p_vs_rest"].to_numpy(dtype=np.float64)
            )
            df.loc[mask_sub, "fdr_scope"] = f"targeted_panel_BH_FDR (TCGA-SARC:{grp}, subtype_vs_rest k={k_sub})"
        df.loc[mask_all, "fdr_scope"] = (
            f"targeted_panel_BH_FDR (TCGA-SARC:{grp}, kw k={int(mask_all.sum())})"
        )
    return df


def _fit_cox_single(
    time: np.ndarray,
    status: np.ndarray,
    exog_df: pd.DataFrame,
    target_col: str,
) -> tuple[float, float, float, float, float, float, bool]:
    """Fit PHReg and return (hr, ci_lo, ci_hi, p, ph_rho, ph_p, ok)."""
    if exog_df.empty or target_col not in exog_df.columns:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False
    cols = [target_col] + [c for c in exog_df.columns if c != target_col]
    X = exog_df[cols].astype(np.float64).copy()

    # Drop zero-variance nuisance columns only.
    keep = [target_col]
    for c in cols[1:]:
        vals = X[c].to_numpy(dtype=np.float64)
        if np.isfinite(vals).all() and float(np.std(vals)) > 1e-10:
            keep.append(c)
    X = X[keep]
    if float(np.std(X[target_col].to_numpy(dtype=np.float64))) <= 1e-10:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = PHReg(time, X.to_numpy(dtype=np.float64), status=status)
            res = model.fit(disp=False)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False

    beta = float(res.params[0]) if len(res.params) else np.nan
    se = float(res.bse[0]) if len(res.bse) else np.nan
    pval = float(res.pvalues[0]) if len(res.pvalues) else np.nan
    if (
        not np.isfinite(beta)
        or not np.isfinite(se)
        or se <= 0.0
        or abs(beta) > 10.0
        or se > 10.0
    ):
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False

    z_crit = 1.959963984540054
    hr = float(np.exp(beta))
    ci_lo = float(np.exp(beta - z_crit * se))
    ci_hi = float(np.exp(beta + z_crit * se))
    if not (np.isfinite(hr) and np.isfinite(ci_lo) and np.isfinite(ci_hi)):
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False

    # Schoenfeld residuals vs event time correlation check for proportional hazards.
    ph_rho = ph_p = np.nan
    try:
        sr = res.schoenfeld_residuals
        if sr is not None and sr.shape[0] == len(time):
            ev_mask = (status == 1) & np.isfinite(sr[:, 0]) & np.isfinite(time)
            if int(ev_mask.sum()) >= 5 and float(np.std(sr[ev_mask, 0])) > 0.0:
                sp = stats.spearmanr(time[ev_mask], sr[ev_mask, 0])
                ph_rho = float(sp.statistic) if np.isfinite(sp.statistic) else np.nan
                ph_p = float(sp.pvalue) if np.isfinite(sp.pvalue) else np.nan
    except Exception:
        ph_rho = ph_p = np.nan

    return hr, ci_lo, ci_hi, pval, ph_rho, ph_p, True


def _build_clinical_design(
    sub_clin: pd.DataFrame,
    status_arr: np.ndarray,
    min_samples_subtype: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Build standardized clinical covariate DataFrame (age_z, sex_male, subtype dummies)."""
    cov_parts: dict[str, pd.Series] = {}
    labels: list[str] = []

    if "AGE_NUM" in sub_clin.columns:
        age = pd.to_numeric(sub_clin["AGE_NUM"], errors="coerce")
        if age.notna().sum() >= max(len(sub_clin) - 5, 5):
            age_filled = age.fillna(float(age.median()))
            sd = float(age_filled.std(ddof=1))
            if np.isfinite(sd) and sd > 0:
                cov_parts["age_z"] = (age_filled - float(age_filled.mean())) / sd
                labels.append("age")

    if "SEX_MALE" in sub_clin.columns:
        sex = pd.to_numeric(sub_clin["SEX_MALE"], errors="coerce")
        if sex.notna().all() and sex.nunique() >= 2:
            cov_parts["sex_male"] = sex
            labels.append("sex")

    if "SUBTYPE_HARMONIZED" in sub_clin.columns:
        st = sub_clin["SUBTYPE_HARMONIZED"].astype(str)
        # Keep subtypes meeting both sample count and >=2 events so PHReg remains identifiable.
        keep_st: list[str] = []
        for s, cnt in st.value_counts().items():
            ev_s = int(status_arr[(st == s).to_numpy()].sum())
            if int(cnt) >= min_samples_subtype and ev_s >= 2:
                keep_st.append(str(s))
        if len(keep_st) >= 2:
            st_col = st.where(st.isin(keep_st), "Other")
            # Drop the most frequent category as reference.
            counts_col = st_col.value_counts()
            # Ensure "Other" also has >=2 events; otherwise fold into reference.
            if "Other" in counts_col.index and int(status_arr[(st_col == "Other").to_numpy()].sum()) < 2:
                ref_cat = str(counts_col.index[0])
                st_col = st_col.replace("Other", ref_cat)
                counts_col = st_col.value_counts()
            if len(counts_col) >= 2:
                ref_cat = str(counts_col.index[0])
                for cat in sorted(counts_col.index):
                    if str(cat) == ref_cat:
                        continue
                    cov_parts[f"sub_{cat}"] = (st_col == cat).astype(np.float64)
                labels.append(f"subtype(ref={ref_cat})")

    if "GRADE_CAT" in sub_clin.columns:
        gr = sub_clin["GRADE_CAT"].fillna("").astype(str).str.strip()
        valid_gr = gr != ""
        if int(valid_gr.sum()) >= max(len(sub_clin) - 5, 5):
            # Replace rare missing entries with empty -> exclude from grade dummy creation unless >=2 populated levels pass.
            gr_pop = gr[valid_gr]
            keep_g: list[str] = []
            for g_val, g_cnt in gr_pop.value_counts().items():
                ev_g = int(status_arr[(gr == g_val).to_numpy()].sum())
                if int(g_cnt) >= min_samples_subtype and ev_g >= 2:
                    keep_g.append(str(g_val))
            if len(keep_g) >= 2:
                # Impute rare missing/small levels to reference category (most frequent eligible level).
                counts_g = gr_pop[gr_pop.isin(keep_g)].value_counts()
                ref_g = str(counts_g.index[0])
                gr_col = gr.where(gr.isin(keep_g), ref_g)
                for cat in sorted(keep_g):
                    if cat == ref_g:
                        continue
                    cov_parts[f"grade_{cat}"] = (gr_col == cat).astype(np.float64)
                labels.append(f"grade(ref={ref_g})")

    return pd.DataFrame(cov_parts, index=sub_clin.index), labels


def compute_survival_table(
    clin_df: pd.DataFrame,
    z_df: pd.DataFrame,
    sig_meta: dict[str, dict[str, Any]],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Compute KM/log-rank, univariate, clinical-adjusted, and TME-adjusted Cox PH models."""
    pc_cfg = config.statistics.patient_cohort
    min_ev = pc_cfg.min_events_survival
    min_sub = pc_cfg.min_samples_subtype

    rows: list[dict[str, Any]] = []
    for ep in pc_cfg.endpoints:
        ep_u = str(ep).strip().upper()
        t_col = f"{ep_u}_MONTHS"
        s_col = f"{ep_u}_STATUS"
        if t_col not in clin_df.columns or s_col not in clin_df.columns:
            logger.warning("Endpoint %s skipped: missing %s or %s", ep_u, t_col, s_col)
            continue

        time_all = pd.to_numeric(clin_df[t_col], errors="coerce")
        status_all = clin_df[s_col].map(_parse_survival_status)
        base_valid = time_all.notna() & (time_all > 0.0) & status_all.isin([0.0, 1.0])

        for sig_name, meta in sig_meta.items():
            if meta["n_genes_present"] == 0:
                continue
            sc = pd.to_numeric(z_df[sig_name], errors="coerce")
            mask = base_valid & sc.notna()
            n_pat = int(mask.sum())
            n_ev = int(status_all[mask].sum()) if n_pat > 0 else 0

            if n_ev < min_ev or n_pat < max(min_ev + 2, 10):
                rows.append(
                    {
                        "endpoint": ep_u,
                        "signature": sig_name,
                        "signature_group": meta["group"],
                        "status": f"insufficient_events (n={n_pat}, events={n_ev})",
                        "n_patients": n_pat,
                        "n_events": n_ev,
                    }
                )
                continue

            sub_clin = clin_df.loc[mask].copy()
            t_arr = time_all[mask].to_numpy(dtype=np.float64)
            s_arr = status_all[mask].to_numpy(dtype=np.float64)
            x_arr = sc[mask].to_numpy(dtype=np.float64)

            # Median split Kaplan-Meier & log-rank
            med_x = float(np.median(x_arr))
            hi_m = x_arr >= med_x
            lo_m = ~hi_m
            km_med_hi = km_med_lo = lr_chi2 = lr_p = np.nan
            if hi_m.sum() >= 2 and lo_m.sum() >= 2:
                try:
                    sf_hi = SurvfuncRight(t_arr[hi_m], s_arr[hi_m])
                    q_hi = sf_hi.quantile(0.5)
                    km_med_hi = float(q_hi) if np.isfinite(q_hi) else np.nan
                except Exception:
                    km_med_hi = np.nan
                try:
                    sf_lo = SurvfuncRight(t_arr[lo_m], s_arr[lo_m])
                    q_lo = sf_lo.quantile(0.5)
                    km_med_lo = float(q_lo) if np.isfinite(q_lo) else np.nan
                except Exception:
                    km_med_lo = np.nan
                try:
                    chi2, p_lr = survdiff(t_arr, s_arr, hi_m.astype(int))
                    lr_chi2 = float(chi2) if np.isfinite(chi2) else np.nan
                    lr_p = float(p_lr) if np.isfinite(p_lr) else np.nan
                except Exception:
                    lr_chi2 = lr_p = np.nan

            # Univariate Cox PH
            uni_df = pd.DataFrame({"score": x_arr}, index=sub_clin.index)
            u_hr, u_lo, u_hi, u_p, u_ph_rho, u_ph_p, u_ok = _fit_cox_single(t_arr, s_arr, uni_df, "score")

            # Clinical-adjusted Cox PH (never fall back to univariate as "adjusted")
            clin_covs, cov_labels = _build_clinical_design(sub_clin, s_arr, min_sub)
            if not clin_covs.empty and cov_labels:
                adj_df = pd.concat([uni_df, clin_covs], axis=1)
                a_hr, a_lo, a_hi, a_p, a_ph_rho, a_ph_p, a_ok = _fit_cox_single(t_arr, s_arr, adj_df, "score")
            else:
                a_hr = a_lo = a_hi = a_p = a_ph_rho = a_ph_p = np.nan
                a_ok = False
            ph_rho = a_ph_rho if a_ok else u_ph_rho
            ph_p = a_ph_p if a_ok else u_ph_p
            ph_ok = bool(ph_p >= 0.05) if np.isfinite(ph_p) else None

            # TME / purity-proxy-adjusted Cox PH (for primary_pathway signatures only)
            tme_hr = tme_lo = tme_hi = tme_p = np.nan
            if meta["group"] == "primary_pathway":
                tme_parts: dict[str, pd.Series] = {}
                for tme_col in ("immune_composite", "stromal_caf_ecm"):
                    if tme_col in z_df.columns:
                        tv = pd.to_numeric(z_df.loc[mask, tme_col], errors="coerce")
                        if tv.notna().all() and float(tv.std(ddof=1)) > 0:
                            tme_parts[tme_col] = tv
                if tme_parts:
                    parts_for_tme = [uni_df]
                    if not clin_covs.empty:
                        parts_for_tme.append(clin_covs)
                    parts_for_tme.append(pd.DataFrame(tme_parts, index=sub_clin.index))
                    tme_df = pd.concat(parts_for_tme, axis=1)
                    tme_hr, tme_lo, tme_hi, tme_p, _, _, _ = _fit_cox_single(t_arr, s_arr, tme_df, "score")

            rows.append(
                {
                    "endpoint": ep_u,
                    "signature": sig_name,
                    "signature_group": meta["group"],
                    "status": "evaluated" if (u_ok or a_ok) else "cox_failed_to_converge",
                    "n_patients": n_pat,
                    "n_events": n_ev,
                    "km_n_high": int(hi_m.sum()),
                    "km_events_high": int(s_arr[hi_m].sum()),
                    "km_median_months_high": km_med_hi,
                    "km_n_low": int(lo_m.sum()),
                    "km_events_low": int(s_arr[lo_m].sum()),
                    "km_median_months_low": km_med_lo,
                    "logrank_chi2": lr_chi2,
                    "logrank_p": lr_p,
                    "panel_bh_fdr_logrank": np.nan,
                    "uni_hr": u_hr,
                    "uni_ci95_low": u_lo,
                    "uni_ci95_high": u_hi,
                    "uni_p": u_p,
                    "panel_bh_fdr_uni": np.nan,
                    "adj_n": n_pat if a_ok else np.nan,
                    "adj_events": n_ev if a_ok else np.nan,
                    "adj_covariates": "+".join(cov_labels) if cov_labels else "none",
                    "adj_hr": a_hr,
                    "adj_ci95_low": a_lo,
                    "adj_ci95_high": a_hi,
                    "adj_p": a_p,
                    "panel_bh_fdr_adj": np.nan,
                    "tme_adj_hr": tme_hr,
                    "tme_adj_ci95_low": tme_lo,
                    "tme_adj_ci95_high": tme_hi,
                    "tme_adj_p": tme_p,
                    "panel_bh_fdr_tme_adj": np.nan,
                    "ph_schoenfeld_rho": ph_rho,
                    "ph_schoenfeld_p": ph_p,
                    "ph_assumption_ok": ph_ok,
                    "fdr_scope": "",
                }
            )

    df = pd.DataFrame(rows, columns=SURVIVAL_OUT_COLS)
    if df.empty:
        return df

    # Apply BH-FDR strictly within (endpoint, signature_group).
    for (ep, grp), idx in df.groupby(["endpoint", "signature_group"]).groups.items():
        ev_idx = df.loc[idx].index[df.loc[idx, "status"] == "evaluated"]
        k = int(len(ev_idx))
        if k == 0:
            continue
        df.loc[ev_idx, "panel_bh_fdr_logrank"] = _bh_adjust(df.loc[ev_idx, "logrank_p"].to_numpy(dtype=float))
        df.loc[ev_idx, "panel_bh_fdr_uni"] = _bh_adjust(df.loc[ev_idx, "uni_p"].to_numpy(dtype=float))
        df.loc[ev_idx, "panel_bh_fdr_adj"] = _bh_adjust(df.loc[ev_idx, "adj_p"].to_numpy(dtype=float))
        df.loc[ev_idx, "panel_bh_fdr_tme_adj"] = _bh_adjust(df.loc[ev_idx, "tme_adj_p"].to_numpy(dtype=float))
        df.loc[ev_idx, "fdr_scope"] = f"targeted_panel_BH_FDR (TCGA-SARC:{ep}:{grp}, k={k})"
    return df


def compute_tme_correlations_table(
    clin_df: pd.DataFrame,
    z_df: pd.DataFrame,
    sig_meta: dict[str, dict[str, Any]],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Correlate primary pathway signatures with TME proxies & proliferation (raw + subtype-adjusted HC3)."""
    min_corr = config.statistics.patient_cohort.min_corr_samples
    primary_names = [k for k, m in sig_meta.items() if m["group"] == "primary_pathway" and m["n_genes_present"] > 0]
    tme_names = [k for k, m in sig_meta.items() if m["group"] == "tme_proxy" and m["n_genes_present"] > 0]
    if "proliferation_score" in primary_names:
        tme_targets = tme_names + ["proliferation_score"]
    else:
        tme_targets = list(tme_names)

    sub_series = clin_df["SUBTYPE_HARMONIZED"].astype(str)
    rows: list[dict[str, Any]] = []
    for p_sig in primary_names:
        pv = pd.to_numeric(z_df[p_sig], errors="coerce")
        for t_sig in tme_targets:
            if p_sig == t_sig:
                continue
            tv = pd.to_numeric(z_df[t_sig], errors="coerce")
            mask = pv.notna() & tv.notna()
            n_val = int(mask.sum())
            if n_val < min_corr:
                continue
            n_sp, rho, ci_lo, ci_hi, sp_p = _spearman_fisher_ci95(
                pv[mask].to_numpy(dtype=np.float64),
                tv[mask].to_numpy(dtype=np.float64),
            )

            # Subtype-adjusted OLS with HC3 robust SE (dropping singleton subtypes).
            adj_beta = adj_se = adj_p = np.nan
            st_sub = sub_series[mask]
            keep_st = [str(s) for s, c in st_sub.value_counts().items() if int(c) >= 2]
            ok_idx = st_sub.index[st_sub.isin(keep_st)] if keep_st else st_sub.index
            if len(ok_idx) >= min_corr:
                y_mat = pv.loc[ok_idx].to_numpy(dtype=np.float64).reshape(-1, 1)
                x_main = tv.loc[ok_idx].to_numpy(dtype=np.float64)
                st_ok = sub_series.loc[ok_idx]
                Z_cols = [np.ones(len(ok_idx), dtype=np.float64)]
                st_counts = st_ok.value_counts()
                if len(st_counts) >= 2:
                    ref_cat = str(st_counts.index[0])
                    for cat in sorted(st_counts.index):
                        if str(cat) == ref_cat:
                            continue
                        Z_cols.append((st_ok == cat).astype(np.float64).to_numpy())
                Z_mat = np.column_stack(Z_cols)
                betas, ses, pvals = fit_ols_hc3_batch(y_mat, x_main, Z_mat)
                if len(betas) == 1 and np.isfinite(betas[0]) and np.isfinite(ses[0]):
                    adj_beta = float(betas[0])
                    adj_se = float(ses[0])
                    adj_p = float(pvals[0])

            rows.append(
                {
                    "primary_signature": p_sig,
                    "tme_or_confounder": t_sig,
                    "n_patients": int(n_sp),
                    "spearman_rho": rho,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "spearman_p": sp_p,
                    "panel_bh_fdr_spearman": np.nan,
                    "subtype_adj_beta": adj_beta,
                    "subtype_adj_se": adj_se,
                    "subtype_adj_p": adj_p,
                    "panel_bh_fdr_subtype_adj": np.nan,
                    "fdr_scope": "",
                }
            )

    df = pd.DataFrame(rows, columns=TME_CORR_OUT_COLS)
    if not df.empty:
        k = int(len(df))
        df["panel_bh_fdr_spearman"] = _bh_adjust(df["spearman_p"].to_numpy(dtype=float))
        df["panel_bh_fdr_subtype_adj"] = _bh_adjust(df["subtype_adj_p"].to_numpy(dtype=float))
        df["fdr_scope"] = f"targeted_panel_BH_FDR (TCGA-SARC:tme_corr, k={k})"
    return df


def _compute_depmap_concordance(
    clin_df: pd.DataFrame,
    expr_tcga: pd.DataFrame,
    config: PipelineConfig,
    raw_dir: Path,
) -> dict[str, Any]:
    """Compare adult sarcoma subtype median expression between TCGA-SARC and DepMap cell lines."""
    model_fn = config.data.files.model.filename
    expr_fn = config.data.files.omics_expression.filename
    if not model_fn or not expr_fn:
        return {"available": False, "reason": "depmap_files_not_configured"}
    model_path = raw_dir / model_fn
    expr_path = raw_dir / expr_fn
    if not model_path.exists() or not expr_path.exists():
        return {"available": False, "reason": "depmap_files_missing"}

    try:
        model_df = pd.read_csv(model_path, low_memory=False)
        model_df["ModelID"] = model_df["ModelID"].astype(str).str.strip()
        dm_expr = load_omics_gene_matrix(expr_path)
    except Exception as exc:
        return {"available": False, "reason": f"load_error: {exc}"}

    def _map_dm_subtype(row: pd.Series) -> str:
        pd_str = str(row.get("OncotreePrimaryDisease", "") or "").strip().lower()
        st_str = str(row.get("OncotreeSubtype", "") or "").strip().lower()
        # Strict explicit histology matching (excludes WDLPS & unspecified Liposarcoma from DDLPS).
        if "dedifferentiated liposarcoma" in st_str or "dedifferentiated liposarcoma" in pd_str:
            return "DDLPS"
        if "leiomyosarcoma" in st_str or "leiomyosarcoma" in pd_str:
            return "LMS"
        if "undifferentiated pleomorphic" in st_str or "undifferentiated pleomorphic" in pd_str:
            return "UPS"
        if "myxofibrosarcoma" in st_str or "myxofibrosarcoma" in pd_str:
            return "MFS"
        if "synovial sarcoma" in st_str or "synovial sarcoma" in pd_str:
            return "SS"
        if "malignant peripheral nerve sheath" in st_str or "mpnst" in st_str or "malignant peripheral nerve sheath" in pd_str or "mpnst" in pd_str:
            return "MPNST"
        return ""

    genes = sorted(set(get_patient_cohort_required_genes(config)) & set(expr_tcga.columns) & set(dm_expr.columns))
    if not genes:
        return {"available": False, "reason": "no_shared_genes"}

    sarc_dm = model_df[model_df["ModelID"].isin(dm_expr.index)].copy()
    sarc_dm["_tcga_sub"] = sarc_dm.apply(_map_dm_subtype, axis=1)
    sarc_dm = sarc_dm[sarc_dm["_tcga_sub"] != ""].copy()
    if sarc_dm.empty:
        return {"available": True, "n_shared_genes": len(genes), "n_depmap_duplicates_removed": 0, "histology_matching": "strict_explicit_subtype_deduplicated", "by_subtype": {}}

    # Patient-level deduplication (keep lowest missing-rate representative per PatientID).
    miss_rate = dm_expr[genes].isna().mean(axis=1)
    sarc_dm_dedup, n_dup_dm = _deduplicate_models(
        sarc_dm,
        set(sarc_dm["ModelID"].astype(str)),
        miss_rate,
        deduplicate=True,
    )

    out_sub: dict[str, Any] = {}
    for sub in ("LMS", "DDLPS", "UPS", "MFS", "SS", "MPNST"):
        t_ids = clin_df.index[clin_df["SUBTYPE_HARMONIZED"] == sub].tolist()
        d_ids = sarc_dm_dedup.loc[sarc_dm_dedup["_tcga_sub"] == sub, "ModelID"].astype(str).tolist()
        if len(t_ids) < 3 or len(d_ids) < 2:
            out_sub[sub] = {"n_tcga": len(t_ids), "n_depmap": len(d_ids), "spearman_rho": None, "p": None}
            continue
        t_med = expr_tcga.loc[t_ids, genes].median(axis=0).to_numpy(dtype=np.float64)
        d_med = dm_expr.loc[d_ids, genes].median(axis=0).to_numpy(dtype=np.float64)
        n_g, rho, _, _, pval = _spearman_fisher_ci95(t_med, d_med)
        out_sub[sub] = {
            "n_tcga": int(len(t_ids)),
            "n_depmap": int(len(d_ids)),
            "n_genes": int(n_g),
            "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
            "p": float(pval) if np.isfinite(pval) else None,
        }
    return {
        "available": True,
        "n_shared_genes": len(genes),
        "n_depmap_duplicates_removed": int(n_dup_dm),
        "histology_matching": "strict_explicit_subtype_deduplicated",
        "by_subtype": out_sub,
    }


def plot_patient_cohort_summary(
    clin_df: pd.DataFrame,
    z_df: pd.DataFrame,
    pathway_df: pd.DataFrame,
    survival_df: pd.DataFrame,
    tme_corr_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 2x2 summary figure for Phase 3B TCGA-SARC patient cohort analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.2))

    # Panel A: Subtype mean z-score heatmap
    ax_a = axes[0, 0]
    pw_sub = pathway_df[
        (pathway_df["subtype"] != "all_tcga_sarc")
        & (pathway_df["signature_group"] == "primary_pathway")
    ] if not pathway_df.empty else pd.DataFrame()
    if pw_sub.empty:
        ax_a.text(0.5, 0.5, "No TCGA-SARC pathway data", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_axis_off()
    else:
        piv = pw_sub.pivot(index="signature", columns="subtype", values="mean_z")
        order_pref = [
            "selenocysteine_biosynthesis", "seleno_core", "gpx4_ferroptosis_defense",
            "fes_cluster_biogenesis", "emc_complex", "mesenchymal_emt",
            "proliferation_score", "gpx4_single_gene", "slfn11_single_gene",
            "emc2_single_gene", "mmgt1_single_gene",
        ]
        rows_ord = [r for r in order_pref if r in piv.index] + [r for r in piv.index if r not in order_pref]
        piv = piv.loc[rows_ord]
        arr = piv.to_numpy(dtype=np.float64)
        vmax = max(0.8, float(np.nanmax(np.abs(arr)))) if np.isfinite(arr).any() else 1.0
        im = ax_a.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax_a.set_xticks(np.arange(len(piv.columns)))
        ax_a.set_xticklabels([str(c) for c in piv.columns], rotation=28, ha="right", fontsize=8.5)
        ax_a.set_yticks(np.arange(len(piv.index)))
        ax_a.set_yticklabels([str(r) for r in piv.index], fontsize=8.0)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = arr[i, j]
                if np.isfinite(val):
                    ax_a.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="black" if abs(val) < 0.65 * vmax else "white")
        fig.colorbar(im, ax=ax_a, fraction=0.04, pad=0.02, label="Mean z-score")
        ax_a.set_title("A. TCGA-SARC Subtype Pathway Expression\n(Mean standardized z-score)", fontsize=10.5, fontweight="bold")

    # Panel B: Clinical-adjusted Cox HR forest plot (OS & PFS)
    ax_b = axes[0, 1]
    sv_ev = survival_df[
        (survival_df["status"] == "evaluated")
        & (survival_df["signature_group"] == "primary_pathway")
        & (survival_df["adj_hr"].notna())
    ] if not survival_df.empty else pd.DataFrame()
    if sv_ev.empty:
        ax_b.text(0.5, 0.5, "No adjusted Cox PH results", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_axis_off()
    else:
        sigs_b = [s for s in PRIMARY_PATHWAY_SIGNATURES if s in set(sv_ev["signature"])]
        if "proliferation_score" in set(sv_ev["signature"]):
            sigs_b.append("proliferation_score")
        for s in sorted(set(sv_ev["signature"])):
            if s not in sigs_b:
                sigs_b.append(s)
        y_base = np.arange(len(sigs_b), dtype=float)
        ep_specs = [("OS", -0.17, "#d62728", "o", "OS (adj. Cox)"), ("PFS", 0.17, "#1f77b4", "s", "PFS (adj. Cox)")]
        for ep, offset, color, marker, label in ep_specs:
            sub = sv_ev[sv_ev["endpoint"] == ep].set_index("signature")
            xs, ys, lo_e, hi_e = [], [], [], []
            for idx, s in enumerate(sigs_b):
                if s not in sub.index:
                    continue
                r = sub.loc[s]
                hr = float(r["adj_hr"])
                lo = float(r["adj_ci95_low"]) if pd.notna(r["adj_ci95_low"]) else hr
                hi = float(r["adj_ci95_high"]) if pd.notna(r["adj_ci95_high"]) else hr
                xs.append(hr)
                ys.append(y_base[idx] + offset)
                lo_e.append(max(0.0, hr - lo))
                hi_e.append(max(0.0, hi - hr))
            if xs:
                ax_b.errorbar(xs, ys, xerr=[lo_e, hi_e], fmt=marker, color=color, ecolor=color, capsize=2.5, markersize=5.5, linestyle="none", label=label)
        ax_b.axvline(1.0, color="#555555", ls="--", lw=1.0)
        ax_b.set_xscale("log")
        ax_b.set_yticks(y_base)
        ax_b.set_yticklabels(sigs_b, fontsize=8.0)
        ax_b.invert_yaxis()
        ax_b.set_xlabel("Adjusted Hazard Ratio per 1 SD (95% CI, log scale)", fontsize=9.0)
        cov_raw = (
            sv_ev["adj_covariates"]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )
        cov_tokens: list[str] = []
        for entry in cov_raw:
            if entry.lower() in {"", "none"}:
                continue
            for tok in entry.split("+"):
                clean_tok = re.sub(r"\([^)]*\)", "", tok).strip()
                if clean_tok and clean_tok not in cov_tokens:
                    cov_tokens.append(clean_tok)
        cov_subtitle = " + ".join(cov_tokens) if cov_tokens else "no covariates"
        ax_b.set_title(f"B. Clinical-Adjusted Cox PH (OS & PFS)\n({cov_subtitle})", fontsize=10.5, fontweight="bold")
        ax_b.grid(axis="x", alpha=0.25, ls=":")
        ax_b.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")

    # Panel C: Kaplan-Meier OS curve for seleno_core (High vs Low median split)
    ax_c = axes[1, 0]
    km_drawn = False
    if not clin_df.empty and not z_df.empty and "seleno_core" in z_df.columns and {"OS_MONTHS", "OS_STATUS"}.issubset(clin_df.columns):
        t_os = pd.to_numeric(clin_df["OS_MONTHS"], errors="coerce")
        s_os = clin_df["OS_STATUS"].map(_parse_survival_status)
        sc = pd.to_numeric(z_df["seleno_core"], errors="coerce")
        m = t_os.notna() & (t_os > 0) & s_os.isin([0.0, 1.0]) & sc.notna()
        if int(m.sum()) >= 10:
            t_arr = t_os[m].to_numpy(dtype=np.float64)
            s_arr = s_os[m].to_numpy(dtype=np.float64)
            x_arr = sc[m].to_numpy(dtype=np.float64)
            hi = x_arr >= float(np.median(x_arr))
            lo = ~hi
            if hi.sum() >= 2 and lo.sum() >= 2:
                sf_hi = SurvfuncRight(t_arr[hi], s_arr[hi])
                sf_lo = SurvfuncRight(t_arr[lo], s_arr[lo])
                ax_c.step(np.r_[0.0, sf_hi.surv_times], np.r_[1.0, sf_hi.surv_prob], where="post", color="#d62728", lw=2.0, label=f"High >= median (n={int(hi.sum())})")
                ax_c.step(np.r_[0.0, sf_lo.surv_times], np.r_[1.0, sf_lo.surv_prob], where="post", color="#1f77b4", lw=2.0, label=f"Low < median (n={int(lo.sum())})")
                ann = ""
                if not survival_df.empty:
                    rr = survival_df[(survival_df["endpoint"] == "OS") & (survival_df["signature"] == "seleno_core")]
                    if not rr.empty and rr.iloc[0]["status"] == "evaluated":
                        r0 = rr.iloc[0]
                        lr_p_txt = f"{float(r0['logrank_p']):.3g}" if pd.notna(r0.get("logrank_p")) else "NA"
                        if pd.notna(r0.get("adj_hr")) and pd.notna(r0.get("adj_ci95_low")) and pd.notna(r0.get("adj_ci95_high")):
                            hr_line = f"Adj. HR = {float(r0['adj_hr']):.2f} [{float(r0['adj_ci95_low']):.2f}-{float(r0['adj_ci95_high']):.2f}]"
                        elif pd.notna(r0.get("uni_hr")) and pd.notna(r0.get("uni_ci95_low")) and pd.notna(r0.get("uni_ci95_high")):
                            hr_line = f"Uni. HR = {float(r0['uni_hr']):.2f} [{float(r0['uni_ci95_low']):.2f}-{float(r0['uni_ci95_high']):.2f}]"
                        else:
                            hr_line = "HR = NA"
                        ann = f"Log-rank p = {lr_p_txt}\n{hr_line}"
                if ann:
                    ax_c.text(0.97, 0.96, ann, transform=ax_c.transAxes, ha="right", va="top", fontsize=8.5, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"})
                ax_c.set_ylim(-0.02, 1.04)
                ax_c.set_xlabel("Overall Survival (months)", fontsize=9.0)
                ax_c.set_ylabel("Survival probability", fontsize=9.0)
                ax_c.set_title("C. Kaplan-Meier OS: seleno_core\n(Median split, TCGA-SARC)", fontsize=10.5, fontweight="bold")
                ax_c.grid(alpha=0.25, ls=":")
                ax_c.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white")
                km_drawn = True
    if not km_drawn:
        ax_c.text(0.5, 0.5, "Insufficient OS data for seleno_core", ha="center", va="center", transform=ax_c.transAxes)
        ax_c.set_axis_off()

    # Panel D: Subtype-adjusted TME correlation heatmap
    ax_d = axes[1, 1]
    if tme_corr_df.empty:
        ax_d.text(0.5, 0.5, "No TME correlation data", ha="center", va="center", transform=ax_d.transAxes)
        ax_d.set_axis_off()
    else:
        piv_d = tme_corr_df.pivot(index="primary_signature", columns="tme_or_confounder", values="subtype_adj_beta")
        arr_d = piv_d.to_numpy(dtype=np.float64)
        vmax_d = max(0.5, float(np.nanmax(np.abs(arr_d)))) if np.isfinite(arr_d).any() else 1.0
        im_d = ax_d.imshow(arr_d, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d, aspect="auto")
        ax_d.set_xticks(np.arange(len(piv_d.columns)))
        ax_d.set_xticklabels([str(c) for c in piv_d.columns], rotation=28, ha="right", fontsize=8.0)
        ax_d.set_yticks(np.arange(len(piv_d.index)))
        ax_d.set_yticklabels([str(r) for r in piv_d.index], fontsize=8.0)
        for i in range(arr_d.shape[0]):
            for j in range(arr_d.shape[1]):
                val = arr_d[i, j]
                if np.isfinite(val):
                    ax_d.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="black" if abs(val) < 0.65 * vmax_d else "white")
        fig.colorbar(im_d, ax=ax_d, fraction=0.04, pad=0.02, label="Subtype-adj. beta (HC3)")
        ax_d.set_title("D. Subtype-Adjusted TME & Proliferation\n(OLS HC3 standardized beta)", fontsize=10.5, fontweight="bold")

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analyze_patient_cohort(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Execute Phase 3B TCGA-SARC patient cohort translation, survival, and TME analysis."""
    base_dir = Path(base_dir).resolve()
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    pw_out = results_dir / "patient_tcga_sarc_pathway_scores.csv"
    sv_out = results_dir / "patient_tcga_sarc_survival.csv"
    tm_out = results_dir / "patient_tcga_sarc_tme_correlations.csv"
    plot_out = results_dir / "patient_tcga_sarc_summary.png"
    audit_path = proc_dir / "patient_cohort_audit.json"

    pc_cfg = config.statistics.patient_cohort
    if not pc_cfg.enabled:
        return {"enabled": False}

    tb_fn = config.data.files.tcga_sarc_tarball.filename
    tb_path = (raw_dir / tb_fn) if tb_fn else None

    if tb_path is None or not tb_path.exists():
        logger.warning("TCGA-SARC bundle not found (%s); writing empty Phase 3B outputs.", tb_path)
        pd.DataFrame(columns=PATHWAY_OUT_COLS).to_csv(pw_out, index=False)
        pd.DataFrame(columns=SURVIVAL_OUT_COLS).to_csv(sv_out, index=False)
        pd.DataFrame(columns=TME_CORR_OUT_COLS).to_csv(tm_out, index=False)
        plot_patient_cohort_summary(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), plot_out)
        audit = {
            "enabled": True,
            "source_present": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "pediatric_coverage_note": _PEDIATRIC_COVERAGE_NOTE,
            "bulk_purity_limitation_note": _BULK_PURITY_LIMITATION_NOTE,
            "output_files": {
                "pathway_scores": pw_out.name,
                "survival": sv_out.name,
                "tme_correlations": tm_out.name,
                "summary_plot": plot_out.name,
            },
        }
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return audit

    clin_df, expr_log2, load_meta = load_tcga_sarc_bundle(
        tb_path,
        exclude_primary_diseases=config.cohort.exclude_primary_diseases,
    )
    z_df, raw_df, sig_meta = compute_signature_scores(expr_log2, config)
    pathway_df = compute_subtype_pathway_table(clin_df, z_df, raw_df, sig_meta, config)
    survival_df = compute_survival_table(clin_df, z_df, sig_meta, config)
    tme_corr_df = compute_tme_correlations_table(clin_df, z_df, sig_meta, config)
    concordance = _compute_depmap_concordance(clin_df, expr_log2, config, raw_dir)

    pathway_df.to_csv(pw_out, index=False)
    survival_df.to_csv(sv_out, index=False)
    tme_corr_df.to_csv(tm_out, index=False)
    plot_patient_cohort_summary(clin_df, z_df, pathway_df, survival_df, tme_corr_df, plot_out)

    endpoint_summary: dict[str, dict[str, int]] = {}
    for ep in pc_cfg.endpoints:
        ep_u = str(ep).strip().upper()
        t_col, s_col = f"{ep_u}_MONTHS", f"{ep_u}_STATUS"
        if t_col in clin_df.columns and s_col in clin_df.columns:
            tv = pd.to_numeric(clin_df[t_col], errors="coerce")
            sv = clin_df[s_col].map(_parse_survival_status)
            m = tv.notna() & (tv > 0.0) & sv.isin([0.0, 1.0])
            endpoint_summary[ep_u] = {"n_valid": int(m.sum()), "n_events": int(sv[m].sum())}

    audit = {
        "enabled": True,
        "source_present": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sha256": compute_sha256(tb_path) if tb_path.is_file() else None,
        "load_meta": load_meta,
        "endpoint_summary": endpoint_summary,
        "signature_coverage": {
            k: {"n_genes_present": v["n_genes_present"], "n_genes_total": v["n_genes_total"], "genes_missing": v["genes_missing"]}
            for k, v in sig_meta.items()
        },
        "depmap_concordance": concordance,
        "n_pathway_rows": int(len(pathway_df)),
        "n_survival_rows": int(len(survival_df)),
        "n_tme_corr_rows": int(len(tme_corr_df)),
        "pediatric_coverage_note": _PEDIATRIC_COVERAGE_NOTE,
        "bulk_purity_limitation_note": _BULK_PURITY_LIMITATION_NOTE,
        "output_files": {
            "pathway_scores": pw_out.name,
            "survival": sv_out.name,
            "tme_correlations": tm_out.name,
            "summary_plot": plot_out.name,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Patient cohort analysis complete: patients=%d, pathway_rows=%d, survival_rows=%d, tme_rows=%d",
        load_meta["n_patients_analyzed"],
        audit["n_pathway_rows"],
        audit["n_survival_rows"],
        audit["n_tme_corr_rows"],
    )
    return audit
