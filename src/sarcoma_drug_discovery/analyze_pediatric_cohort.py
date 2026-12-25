"""Track C: Pediatric/AYA Osteosarcoma patient cohort translation (TARGET GDC `os_target_gdc`)."""

from __future__ import annotations

import json
import logging
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from sarcoma_drug_discovery.analyze_confounders import load_omics_gene_matrix
from sarcoma_drug_discovery.analyze_patient_cohort import (
    PRIMARY_PATHWAY_SIGNATURES,
    SURVIVAL_OUT_COLS,
    TME_PROXY_SIGNATURES,
    _bh_adjust,
    _find_member_in_tar,
    _fit_cox_single,
    _parse_survival_status,
    _read_cbioportal_tsv,
    _spearman_fisher_ci95,
    _welch_diff_ci95,
    build_signature_definitions,
    compute_signature_scores,
    get_patient_cohort_required_genes,
)
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import _deduplicate_models

logger = logging.getLogger(__name__)

DEFAULT_TARGET_OS_FILENAME = "os_target_gdc.tar.gz"
MIN_CENSORED_SURVIVAL = 5
MIN_LIVING_TIME_COMPLETENESS = 0.5
QC_EXCLUDED_OS_MODEL_IDS: tuple[str, ...] = ("ACH-001275",)
QC_EXCLUDED_OS_REASON = (
    "ACH-001275 (OSA 1777) carries canonical synovial sarcoma fusion SS18::SSX2 "
    "and is excluded in the qc_excluded Osteosarcoma concordance view."
)

PATHWAY_SUMMARY_OUT_COLS: list[str] = [
    "signature",
    "signature_group",
    "n_patients",
    "n_genes_present",
    "n_genes_total",
    "mean_log2_expr",
    "sd_log2_expr",
    "median_log2_expr",
    "iqr_log2_expr",
    "q25_log2_expr",
    "q75_log2_expr",
    "target_os_expr_rank",
    "tcga_sarc_mean_log2_expr",
    "tcga_sarc_expr_rank",
    "rank_diff_target_minus_tcga",
    "n_ranked_signatures",
    "platform_comparison_note",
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
    "tcga_sarc_spearman_rho",
    "tcga_sarc_subtype_adj_beta",
    "tcga_sarc_subtype_adj_p",
    "tcga_sarc_panel_bh_fdr_subtype_adj",
    "sign_concordant_vs_tcga_adj_beta",
    "effect_diff_rho_minus_tcga_adj_beta",
    "fdr_scope",
    "comparison_note",
]

_PEDIATRIC_SCOPE_NOTE = (
    "Pediatric/AYA scope covers Osteosarcoma ONLY (TARGET GDC `os_target_gdc`). "
    "Public bulk RNA-seq cohorts for Ewing sarcoma and rhabdomyosarcoma are unavailable on cBioPortal."
)
_CROSS_PLATFORM_NOTE = (
    "Cross-platform caveat: TARGET GDC uses `mrna_seq_tpm`, TCGA-SARC uses `rna_seq_v2_mrna` (RSEM), "
    "and DepMap uses protein-coding log2(TPM+1). Only within-cohort z-scores, standardized slopes, "
    "Spearman correlations, and within-cohort ranks are compared; raw TPM vs RSEM values are never subtracted."
)
_BULK_PURITY_LIMITATION_NOTE = (
    "TARGET GDC Osteosarcoma RNA-seq is bulk tumor tissue mixing malignant osteoblasts with immune "
    "and stromal/bone microenvironment cells. Signature expression and survival associations can be "
    "confounded by tumor purity; TME proxy adjustments (immune_composite, stromal_caf_ecm) are partial controls only."
)
_AGE_CENSORING_NOTE = (
    "GDC censors patient ages <18 to 18 in the `AGE` clinical field. True `AGE_YEARS` is computed "
    "from `-DAYS_TO_BIRTH / 365.25` FIRST before falling back to `AGE` only when `DAYS_TO_BIRTH` is unavailable."
)
PEDIATRIC_SURVIVAL_OUT_COLS: list[str] = list(SURVIVAL_OUT_COLS) + [
    "n_censored",
    "n_living",
    "n_living_with_time",
    "living_time_completeness",
    "n_living_missing_time",
    "vital_status_n_deceased",
    "vital_status_n_living",
    "vital_status_diff_z_dec_vs_liv",
    "vital_status_ci95_low",
    "vital_status_ci95_high",
    "vital_status_welch_p",
    "vital_status_panel_bh_fdr",
    "vital_status_note",
]

_NO_CENSORING_SURVIVAL_NOTE = (
    "cBioPortal os_target_gdc omits OS_MONTHS/follow-up times for living (0:LIVING) patients "
    "(only deceased patients carry DAYS_TO_DEATH). Death-only KM/log-rank/Cox PH models have "
    "zero censored survivors and are scientifically invalid, so they are suppressed. "
    "Exploratory binary vital-status differences (Deceased vs Living, no follow-up time) are reported separately."
)
_INCOMPLETE_CENSORING_SURVIVAL_NOTE = (
    "Survival modeling suppressed due to incomplete censoring follow-up: requires BOTH "
    f"n_censored >= {MIN_CENSORED_SURVIVAL} AND living_time_completeness >= {MIN_LIVING_TIME_COMPLETENESS:.2f}. "
    "Exploratory binary vital-status differences (Deceased vs Living, no follow-up time) are reported separately."
)
_DEPMAP_OS_STAT_UNIT = "across_genes_cohort_median"
_DEPMAP_OS_STAT_UNIT_NOTE = (
    "Spearman rho is computed across genes between cohort median expression profiles "
    "(statistic_unit='across_genes_cohort_median'; e.g., n=94 curated genes). "
    "It is NOT patient-level reproducibility and does NOT demonstrate disease specificity."
)

_PLATFORM_RANK_NOTE = (
    "Within-cohort ranks of mean log2(expr+1) across shared signatures only (1=highest). "
    "Raw TPM and RSEM magnitudes are NOT directly comparable."
)
_TME_COMPARISON_NOTE = (
    "Compares within-cohort dimensionless metrics: TARGET-OS Spearman rho vs adult TCGA-SARC "
    "subtype-adjusted OLS HC3 standardized beta. Raw TPM vs RSEM differences are never computed."
)


def _get_pediatric_cfg(config: PipelineConfig) -> tuple[bool, int, int, list[str]]:
    """Read pediatric_cohort settings safely even before config.py wiring lands."""
    pc = getattr(config.statistics, "pediatric_cohort", None)
    if pc is None:
        return True, 10, 15, ["OS"]
    enabled = bool(getattr(pc, "enabled", True))
    min_ev = int(getattr(pc, "min_events_survival", 10))
    min_corr = int(getattr(pc, "min_corr_samples", 15))
    endpoints = [str(e).strip().upper() for e in getattr(pc, "endpoints", ["OS"]) if str(e).strip()]
    if not endpoints:
        endpoints = ["OS"]
    return enabled, min_ev, min_corr, endpoints


def _get_target_os_filename(config: PipelineConfig) -> str:
    """Resolve target_os_tarball filename safely with default fallback."""
    spec = getattr(config.data.files, "target_os_tarball", None)
    fn = getattr(spec, "filename", None) if spec is not None else None
    return str(fn).strip() if fn else DEFAULT_TARGET_OS_FILENAME


def _sanitize_finite_df(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-inf with NaN in all numeric columns so CSV outputs contain zero inf."""
    if df.empty:
        return df
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        arr = out[num_cols].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        out[num_cols] = arr
    return out


def _is_normal_pediatric_sample(
    sample_id: str,
    patient_id: str,
    specimen_type: object,
    sample_type: object,
) -> bool:
    """Detect normal tissue/blood samples by clinical type labels or barcode code."""
    for val in (specimen_type, sample_type):
        text = "" if pd.isna(val) else str(val).strip().lower()
        if "normal" in text:
            return True

    sid = str(sample_id).strip().upper()
    pid = str(patient_id).strip().upper()
    parts = sid.split("-")
    if len(parts) >= 4:
        code = "".join(ch for ch in parts[3][:2] if ch.isdigit())
        if code and int(code) >= 10:
            return True

    # Strip leading PATIENT_ID so a patient ID containing '-11' is not misclassified as normal.
    suffix = sid[len(pid):] if pid and sid.startswith(pid) else sid
    if re.search(r"(?:^|-)11(?:[A-Z]|$|-)", suffix):
        return True
    return False


def _is_primary_pediatric_sample(
    sample_id: str,
    specimen_type: object,
    sample_type: object,
) -> bool:
    """Detect primary tumor samples by clinical labels or barcode '-01'."""
    for val in (specimen_type, sample_type):
        text = "" if pd.isna(val) else str(val).strip().lower()
        if "primary" in text:
            return True
    sid = str(sample_id).strip().upper()
    parts = sid.split("-")
    if len(parts) >= 4 and parts[3].startswith("01"):
        return True
    if re.search(r"-01(?:[A-Z]|$|-)", sid):
        return True
    return False


def _resolve_age_years(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    """Compute true AGE_YEARS from -DAYS_TO_BIRTH / 365.25 BEFORE falling back to AGE."""
    dtb_col = "DAYS_TO_BIRTH" if "DAYS_TO_BIRTH" in df.columns else None
    age_col = next(
        (c for c in ("AGE", "DIAGNOSIS_AGE", "AGE_AT_DIAGNOSIS") if c in df.columns),
        None,
    )

    dtb_vals = pd.to_numeric(df[dtb_col], errors="coerce") if dtb_col else pd.Series(np.nan, index=df.index)
    raw_age_vals = pd.to_numeric(df[age_col], errors="coerce") if age_col else pd.Series(np.nan, index=df.index)

    age_years = np.full(len(df), np.nan, dtype=np.float64)
    age_source = np.full(len(df), "missing", dtype=object)

    dtb_arr = dtb_vals.to_numpy(dtype=np.float64)
    raw_arr = raw_age_vals.to_numpy(dtype=np.float64)

    n_gdc_censored_recovered = 0
    n_fallback_eq_18 = 0

    for i in range(len(df)):
        dtb = dtb_arr[i]
        raw_a = raw_arr[i]
        if np.isfinite(dtb) and dtb < 0.0:
            yr = -dtb / 365.25
            if 0.0 <= yr <= 120.0:
                age_years[i] = yr
                age_source[i] = "days_to_birth"
                if np.isfinite(raw_a) and abs(raw_a - 18.0) < 1e-6 and yr < 18.0:
                    n_gdc_censored_recovered += 1
                continue
        if np.isfinite(raw_a) and 0.0 <= raw_a <= 120.0:
            age_years[i] = raw_a
            age_source[i] = "age_fallback"
            if abs(raw_a - 18.0) < 1e-6:
                n_fallback_eq_18 += 1

    age_s = pd.Series(age_years, index=df.index, name="AGE_YEARS")
    src_s = pd.Series(age_source, index=df.index, name="AGE_SOURCE")

    valid_ages = age_years[np.isfinite(age_years)]
    src_counts = {str(k): int(v) for k, v in src_s.value_counts().items()}
    if valid_ages.size > 0:
        q25, med, q75 = np.percentile(valid_ages, [25, 50, 75])
        summary: dict[str, Any] = {
            "age_source_counts": src_counts,
            "n_valid": int(valid_ages.size),
            "median_years": round(float(med), 2),
            "q25_years": round(float(q25), 2),
            "q75_years": round(float(q75), 2),
            "iqr_years": round(float(q75 - q25), 2),
            "min_years": round(float(np.min(valid_ages)), 2),
            "max_years": round(float(np.max(valid_ages)), 2),
            "n_pediatric_lt18": int(np.sum(valid_ages < 18.0)),
            "n_aya_15_39": int(np.sum((valid_ages >= 15.0) & (valid_ages <= 39.9999))),
            "n_adult_ge40": int(np.sum(valid_ages >= 40.0)),
            "aya_definition": "15-39 years (ages 15-17 overlap with n_pediatric_lt18)",
            "n_gdc_age18_censored_recovered_via_dtb": int(n_gdc_censored_recovered),
            "n_age_fallback_eq_18_potentially_censored": int(n_fallback_eq_18),
        }
    else:
        summary = {
            "age_source_counts": src_counts,
            "n_valid": 0,
            "median_years": None,
            "q25_years": None,
            "q75_years": None,
            "iqr_years": None,
            "min_years": None,
            "max_years": None,
            "n_pediatric_lt18": 0,
            "n_aya_15_39": 0,
            "n_adult_ge40": 0,
            "aya_definition": "15-39 years (ages 15-17 overlap with n_pediatric_lt18)",
            "n_gdc_age18_censored_recovered_via_dtb": 0,
            "n_age_fallback_eq_18_potentially_censored": 0,
        }
    return age_s, src_s, summary


def _populate_os_columns(clin_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure OS_MONTHS and OS_STATUS exist using strict status-specific GDC fallbacks.

    - Deceased patients (`event == 1`) ONLY fall back to `DAYS_TO_DEATH / 30.4375`
      (never to last follow-up columns).
    - Living patients (`event == 0`) ONLY fall back to last follow-up columns
      (`DAYS_TO_LAST_FOLLOW_UP` / `DAYS_LAST_FOLLOWUP` / `DAYS_TO_LAST_FOLLOWUP`) / 30.4375
      (never to `DAYS_TO_DEATH`).
    - Unknown status or missing status-specific time remains `NaN`.
    """
    out = clin_df.copy()
    if "OS_STATUS" not in out.columns and "VITAL_STATUS" in out.columns:
        vs = out["VITAL_STATUS"].astype("object").fillna("").astype(str).str.strip().str.upper()
        out["OS_STATUS"] = np.where(
            vs.isin({"DEAD", "DECEASED", "1", "1:DECEASED"}),
            "1:DECEASED",
            np.where(vs.isin({"ALIVE", "LIVING", "0", "0:LIVING"}), "0:LIVING", ""),
        )

    status_num = (
        out["OS_STATUS"].map(_parse_survival_status)
        if "OS_STATUS" in out.columns
        else pd.Series(np.nan, index=out.index, dtype=np.float64)
    )
    dtd = (
        pd.to_numeric(out["DAYS_TO_DEATH"], errors="coerce")
        if "DAYS_TO_DEATH" in out.columns
        else pd.Series(np.nan, index=out.index, dtype=np.float64)
    )
    fu_col = next(
        (c for c in ("DAYS_TO_LAST_FOLLOW_UP", "DAYS_LAST_FOLLOWUP", "DAYS_TO_LAST_FOLLOWUP") if c in out.columns),
        None,
    )
    dtlf = (
        pd.to_numeric(out[fu_col], errors="coerce")
        if fu_col is not None
        else pd.Series(np.nan, index=out.index, dtype=np.float64)
    )

    fallback_months = pd.Series(np.nan, index=out.index, dtype=np.float64)
    dec_m = status_num == 1.0
    liv_m = status_num == 0.0
    fallback_months.loc[dec_m] = dtd.loc[dec_m] / 30.4375
    fallback_months.loc[liv_m] = dtlf.loc[liv_m] / 30.4375

    if "OS_MONTHS" not in out.columns:
        out["OS_MONTHS"] = fallback_months
    else:
        existing = pd.to_numeric(out["OS_MONTHS"], errors="coerce")
        out["OS_MONTHS"] = existing.where(existing.notna(), fallback_months)
    return out


def load_target_os_bundle(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load TARGET GDC Osteosarcoma clinical + RNA-seq data from `.tar.gz` or directory.

    Returns (patient_clinical_df[indexed by PATIENT_ID], expr_log2_df[PATIENT_ID x HUGO_SYMBOL], meta).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TARGET-OS bundle not found: {path}")

    members_used: dict[str, str] = {}
    meta_fetch: dict[str, Any] = {}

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

        mf_cands = sorted(p for p in path.rglob("meta_fetch.json") if p.is_file())
        if mf_cands:
            try:
                meta_fetch = json.loads(mf_cands[0].read_text(encoding="utf-8"))
                members_used["meta_fetch.json"] = str(mf_cands[0].relative_to(path))
            except Exception as exc:
                logger.warning("Failed to parse meta_fetch.json: %s", exc)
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

            mf_member = _find_member_in_tar(tf, "meta_fetch.json")
            if mf_member is not None:
                extracted_mf = tf.extractfile(mf_member)
                if extracted_mf is not None:
                    try:
                        meta_fetch = json.loads(extracted_mf.read().decode("utf-8"))
                        members_used["meta_fetch.json"] = mf_member.name
                    except Exception as exc:
                        logger.warning("Failed to parse meta_fetch.json in %s: %s", path, exc)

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
        smp_raw["PATIENT_ID"] = smp_raw["SAMPLE_ID"].str.slice(0, 16)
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
    expr_gene_x_sample = expr_num.groupby(level=0).median()
    expr_sample_x_gene = expr_gene_x_sample.transpose()
    expr_sample_x_gene.index = expr_sample_x_gene.index.astype(str).str.strip()

    mol_profile_id = str(
        meta_fetch.get("molecular_profile_id")
        or meta_fetch.get("mrna_profile_id")
        or ""
    ).strip() or None
    is_tpm_profile = bool(mol_profile_id and "tpm" in mol_profile_id.lower())

    vals_arr = expr_sample_x_gene.to_numpy(dtype=np.float64)
    finite_vals = vals_arr[np.isfinite(vals_arr)]
    should_log2 = finite_vals.size > 0 and float(np.nanmin(finite_vals)) >= 0.0 and (
        is_tpm_profile or float(np.nanmax(finite_vals)) > 50.0
    )
    if should_log2:
        expr_log2 = pd.DataFrame(
            np.log2(np.clip(vals_arr, 0.0, None) + 1.0),
            index=expr_sample_x_gene.index,
            columns=expr_sample_x_gene.columns,
        )
        expr_transform = "log2(clip(TPM, 0) + 1)"
    else:
        expr_log2 = expr_sample_x_gene.copy()
        expr_transform = "as_provided (already log-scaled or bounded)"

    # Filter out normal samples (SPECIMEN_TYPE / SAMPLE_TYPE containing "Normal" or barcode -11).
    smp_map = smp_raw.copy()
    n_samples_raw = int(len(smp_map))
    spec_col = "SPECIMEN_TYPE" if "SPECIMEN_TYPE" in smp_map.columns else None
    st_col = "SAMPLE_TYPE" if "SAMPLE_TYPE" in smp_map.columns else None

    is_norm = [
        _is_normal_pediatric_sample(
            str(row["SAMPLE_ID"]),
            str(row["PATIENT_ID"]),
            row[spec_col] if spec_col else None,
            row[st_col] if st_col else None,
        )
        for _, row in smp_map.iterrows()
    ]
    n_normal_excluded = int(sum(is_norm))
    smp_map = smp_map.loc[~np.array(is_norm, dtype=bool)].copy()

    # Keep only samples present in RNA-seq with >= 1 finite value.
    expr_valid_samples = set(expr_log2.index[expr_log2.notna().any(axis=1)])
    n_no_expr_excluded = int((~smp_map["SAMPLE_ID"].isin(expr_valid_samples)).sum())
    smp_map = smp_map[smp_map["SAMPLE_ID"].isin(expr_valid_samples)].copy()

    missing_rate = expr_log2.isna().mean(axis=1).to_dict()
    smp_map["_is_primary"] = [
        0
        if _is_primary_pediatric_sample(
            str(row["SAMPLE_ID"]),
            row[spec_col] if spec_col else None,
            row[st_col] if st_col else None,
        )
        else 1
        for _, row in smp_map.iterrows()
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

    # Align expression matrix to surviving patients (indexed by PATIENT_ID).
    sample_to_patient = dict(zip(merged["SAMPLE_ID"], merged["PATIENT_ID"]))
    expr_pat = expr_log2.loc[list(merged["SAMPLE_ID"])].copy()
    expr_pat.index = [sample_to_patient[s] for s in expr_pat.index]
    expr_pat.index.name = "PATIENT_ID"

    clin_df = merged.set_index("PATIENT_ID")
    clin_df.index.name = "PATIENT_ID"

    # Pediatric age rigor: -DAYS_TO_BIRTH / 365.25 FIRST, falling back to AGE.
    age_s, src_s, age_summary = _resolve_age_years(clin_df)
    clin_df["AGE_YEARS"] = age_s
    clin_df["AGE_SOURCE"] = src_s

    sex_col = "SEX" if "SEX" in clin_df.columns else ("GENDER" if "GENDER" in clin_df.columns else None)
    if sex_col:
        sx = clin_df[sex_col].astype("object").fillna("").astype(str).str.strip().str.lower()
        clin_df["SEX_MALE"] = np.where(
            sx.isin({"male", "m"}),
            1.0,
            np.where(sx.isin({"female", "f"}), 0.0, np.nan),
        )
    else:
        clin_df["SEX_MALE"] = np.nan

    clin_df = _populate_os_columns(clin_df)

    sex_counts = {
        "male": int((clin_df["SEX_MALE"] == 1.0).sum()),
        "female": int((clin_df["SEX_MALE"] == 0.0).sum()),
        "missing": int(clin_df["SEX_MALE"].isna().sum()),
    }
    specimen_counts: dict[str, int] = {}
    if spec_col and spec_col in clin_df.columns:
        specimen_counts = {
            str(k): int(v) for k, v in clin_df[spec_col].fillna("Missing").astype(str).value_counts().items()
        }
    elif st_col and st_col in clin_df.columns:
        specimen_counts = {
            str(k): int(v) for k, v in clin_df[st_col].fillna("Missing").astype(str).value_counts().items()
        }

    meta: dict[str, Any] = {
        "source_file": path.name,
        "members_used": members_used,
        "molecular_profile_id": mol_profile_id,
        "meta_fetch": meta_fetch if meta_fetch else None,
        "expression_transform": expr_transform,
        "n_genes_loaded": int(expr_pat.shape[1]),
        "n_patients_clinical_raw": int(len(pat_raw)),
        "n_samples_clinical_raw": n_samples_raw,
        "n_normal_samples_excluded": n_normal_excluded,
        "n_samples_without_expression": n_no_expr_excluded,
        "n_duplicate_samples_removed": n_dup_samples_removed,
        "n_patients_analyzed": int(len(clin_df)),
        "specimen_type_counts_analyzed": specimen_counts,
        "sex_counts": sex_counts,
        "age_years_summary": age_summary,
    }
    return clin_df, expr_pat, meta


def compute_pathway_summary_table(
    raw_df: pd.DataFrame,
    sig_meta: dict[str, dict[str, Any]],
    tcga_pathway_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Summarize signature mean log2 expression and compare within-cohort rank vs TCGA-SARC."""
    tcga_means: dict[str, float] = {}
    tcga_available = False
    if tcga_pathway_path is not None and tcga_pathway_path.exists():
        try:
            tdf = pd.read_csv(tcga_pathway_path)
            if {"signature", "subtype", "mean_log2_expr"}.issubset(tdf.columns):
                t_all = tdf[tdf["subtype"].astype(str) == "all_tcga_sarc"]
                for _, r in t_all.iterrows():
                    val = pd.to_numeric(r["mean_log2_expr"], errors="coerce")
                    if np.isfinite(val):
                        tcga_means[str(r["signature"])] = float(val)
                tcga_available = bool(tcga_means)
        except Exception as exc:
            logger.warning("Could not load TCGA-SARC pathway table %s: %s", tcga_pathway_path, exc)

    rows: list[dict[str, Any]] = []
    for sig_name, meta in sig_meta.items():
        if meta["n_genes_present"] == 0 or sig_name not in raw_df.columns:
            continue
        vals = pd.to_numeric(raw_df[sig_name], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            continue
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        rows.append(
            {
                "signature": sig_name,
                "signature_group": meta["group"],
                "n_patients": int(vals.size),
                "n_genes_present": int(meta["n_genes_present"]),
                "n_genes_total": int(meta["n_genes_total"]),
                "mean_log2_expr": float(np.mean(vals)),
                "sd_log2_expr": float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
                "median_log2_expr": float(med),
                "iqr_log2_expr": float(q75 - q25),
                "q25_log2_expr": float(q25),
                "q75_log2_expr": float(q75),
                "target_os_expr_rank": np.nan,
                "tcga_sarc_mean_log2_expr": tcga_means.get(sig_name, np.nan),
                "tcga_sarc_expr_rank": np.nan,
                "rank_diff_target_minus_tcga": np.nan,
                "n_ranked_signatures": 0,
                "platform_comparison_note": _PLATFORM_RANK_NOTE,
            }
        )

    df = pd.DataFrame(rows, columns=PATHWAY_SUMMARY_OUT_COLS)
    rank_stats: dict[str, Any] = {
        "tcga_reference_available": tcga_available,
        "n_shared_signatures": 0,
        "spearman_rho_mean_expr_rank": None,
        "spearman_p_mean_expr_rank": None,
    }
    if df.empty:
        return df, rank_stats

    shared_mask = df["mean_log2_expr"].notna() & df["tcga_sarc_mean_log2_expr"].notna()
    n_shared = int(shared_mask.sum())
    if n_shared >= 2:
        df.loc[shared_mask, "target_os_expr_rank"] = (
            df.loc[shared_mask, "mean_log2_expr"].rank(ascending=False, method="average")
        )
        df.loc[shared_mask, "tcga_sarc_expr_rank"] = (
            df.loc[shared_mask, "tcga_sarc_mean_log2_expr"].rank(ascending=False, method="average")
        )
        df.loc[shared_mask, "rank_diff_target_minus_tcga"] = (
            df.loc[shared_mask, "target_os_expr_rank"] - df.loc[shared_mask, "tcga_sarc_expr_rank"]
        )
        df.loc[shared_mask, "n_ranked_signatures"] = n_shared
        n_sp, rho, _, _, sp_p = _spearman_fisher_ci95(
            df.loc[shared_mask, "mean_log2_expr"].to_numpy(dtype=np.float64),
            df.loc[shared_mask, "tcga_sarc_mean_log2_expr"].to_numpy(dtype=np.float64),
        )
        rank_stats = {
            "tcga_reference_available": True,
            "n_shared_signatures": int(n_sp),
            "spearman_rho_mean_expr_rank": round(float(rho), 4) if np.isfinite(rho) else None,
            "spearman_p_mean_expr_rank": float(sp_p) if np.isfinite(sp_p) else None,
        }
    else:
        df["target_os_expr_rank"] = df["mean_log2_expr"].rank(ascending=False, method="average")
        df["n_ranked_signatures"] = int(len(df))

    return _sanitize_finite_df(df), rank_stats


def _build_pediatric_clinical_design(
    sub_clin: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Build complete-case standardized clinical covariates (age_years_z, sex_male).

    Never fabricates or falls back to univariate when covariates are unavailable.
    Returns (design_df, cov_labels, valid_mask_aligned_to_sub_clin).
    """
    n = len(sub_clin)
    cov_series: dict[str, pd.Series] = {}
    labels: list[str] = []

    age = pd.to_numeric(sub_clin["AGE_YEARS"], errors="coerce") if "AGE_YEARS" in sub_clin.columns else pd.Series(np.nan, index=sub_clin.index)
    sex = pd.to_numeric(sub_clin["SEX_MALE"], errors="coerce") if "SEX_MALE" in sub_clin.columns else pd.Series(np.nan, index=sub_clin.index)

    age_usable = age.notna().sum() >= 5 and float(age.dropna().std(ddof=1)) > 0.0
    sex_usable = sex.notna().sum() >= 5 and sex.dropna().nunique() >= 2

    if not age_usable and not sex_usable:
        return pd.DataFrame(index=sub_clin.index), [], np.zeros(n, dtype=bool)

    mask = np.ones(n, dtype=bool)
    if age_usable:
        mask &= age.notna().to_numpy()
    if sex_usable:
        mask &= sex.notna().to_numpy()

    idx_keep = sub_clin.index[mask]
    if len(idx_keep) < 5:
        return pd.DataFrame(index=idx_keep), [], mask

    if age_usable:
        age_k = age.loc[idx_keep].astype(np.float64)
        sd = float(age_k.std(ddof=1))
        if np.isfinite(sd) and sd > 0.0:
            cov_series["age_years_z"] = (age_k - float(age_k.mean())) / sd
            labels.append("age_years_z")
    if sex_usable:
        sex_k = sex.loc[idx_keep].astype(np.float64)
        if sex_k.nunique() >= 2:
            cov_series["sex_male"] = sex_k
            labels.append("sex_male")

    if not cov_series:
        return pd.DataFrame(index=idx_keep), [], np.zeros(n, dtype=bool)
    return pd.DataFrame(cov_series, index=idx_keep), labels, mask


def compute_pediatric_survival_table(
    clin_df: pd.DataFrame,
    z_df: pd.DataFrame,
    sig_meta: dict[str, dict[str, Any]],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Compute OS KM/log-rank, univariate Cox, clinical-adjusted Cox (age_years_z+sex_male),
    and TME-adjusted Cox (+immune_composite+stromal_caf_ecm) with Schoenfeld PH checks.

    Rigorously suppresses KM/log-rank/Cox PH if valid censored survivors (status==0 with time>0)
    are absent (as in cBioPortal `os_target_gdc`, where 0:LIVING patients lack OS_MONTHS),
    while reporting exploratory binary vital-status Welch differences (Deceased vs Living).
    """
    _, min_ev, _, endpoints = _get_pediatric_cfg(config)

    rows: list[dict[str, Any]] = []
    for ep_u in endpoints:
        t_col = f"{ep_u}_MONTHS"
        s_col = f"{ep_u}_STATUS"
        if t_col not in clin_df.columns or s_col not in clin_df.columns:
            logger.warning("Pediatric endpoint %s skipped: missing %s or %s", ep_u, t_col, s_col)
            continue

        time_all = pd.to_numeric(clin_df[t_col], errors="coerce")
        status_all = clin_df[s_col].map(_parse_survival_status)
        has_valid_time = time_all.notna() & (time_all > 0.0)
        base_valid = has_valid_time & status_all.isin([0.0, 1.0])

        for sig_name, meta in sig_meta.items():
            if meta["n_genes_present"] == 0 or sig_name not in z_df.columns:
                continue
            sc = pd.to_numeric(z_df[sig_name], errors="coerce")
            mask = base_valid & sc.notna()
            n_pat = int(mask.sum())
            n_ev = int((status_all[mask] == 1.0).sum()) if n_pat > 0 else 0
            n_cens = int((status_all[mask] == 0.0).sum()) if n_pat > 0 else 0

            dec_mask = (status_all == 1.0) & sc.notna()
            liv_mask = (status_all == 0.0) & sc.notna()
            n_living = int(liv_mask.sum())
            has_nonneg_time = time_all.notna() & (time_all >= 0.0)
            n_living_with_time = int((liv_mask & has_nonneg_time).sum())
            n_liv_missing_time = int(n_living - n_living_with_time)
            living_completeness = (
                float(n_living_with_time / n_living) if n_living > 0 else 0.0
            )
            vs_n_dec = int(dec_mask.sum())
            vs_n_liv = n_living
            vs_diff, vs_lo, vs_hi, vs_p = _welch_diff_ci95(
                sc[dec_mask].to_numpy(dtype=np.float64),
                sc[liv_mask].to_numpy(dtype=np.float64),
            )
            vs_note = (
                "Exploratory Deceased vs Living mean z-score diff (NO follow-up time adjustment)"
                if (vs_n_dec >= 2 and vs_n_liv >= 2)
                else ""
            )

            if n_cens == 0 and (n_ev >= min_ev or n_liv_missing_time > 0):
                rows.append(
                    {
                        "endpoint": ep_u,
                        "signature": sig_name,
                        "signature_group": meta["group"],
                        "status": (
                            f"invalid_no_censoring_time (n={n_pat}, events={n_ev}, "
                            f"censored=0, living_missing_time={n_liv_missing_time})"
                        ),
                        "n_patients": n_pat,
                        "n_events": n_ev,
                        "n_censored": 0,
                        "n_living": n_living,
                        "n_living_with_time": n_living_with_time,
                        "living_time_completeness": living_completeness,
                        "n_living_missing_time": n_liv_missing_time,
                        "vital_status_n_deceased": vs_n_dec,
                        "vital_status_n_living": vs_n_liv,
                        "vital_status_diff_z_dec_vs_liv": vs_diff,
                        "vital_status_ci95_low": vs_lo,
                        "vital_status_ci95_high": vs_hi,
                        "vital_status_welch_p": vs_p,
                        "vital_status_panel_bh_fdr": np.nan,
                        "vital_status_note": vs_note,
                        "fdr_scope": "",
                    }
                )
                continue

            if n_cens < MIN_CENSORED_SURVIVAL or living_completeness < MIN_LIVING_TIME_COMPLETENESS:
                rows.append(
                    {
                        "endpoint": ep_u,
                        "signature": sig_name,
                        "signature_group": meta["group"],
                        "status": (
                            f"invalid_incomplete_censoring_time (n={n_pat}, events={n_ev}, "
                            f"censored={n_cens}, living_time_completeness={living_completeness:.3f})"
                        ),
                        "n_patients": n_pat,
                        "n_events": n_ev,
                        "n_censored": n_cens,
                        "n_living": n_living,
                        "n_living_with_time": n_living_with_time,
                        "living_time_completeness": living_completeness,
                        "n_living_missing_time": n_liv_missing_time,
                        "vital_status_n_deceased": vs_n_dec,
                        "vital_status_n_living": vs_n_liv,
                        "vital_status_diff_z_dec_vs_liv": vs_diff,
                        "vital_status_ci95_low": vs_lo,
                        "vital_status_ci95_high": vs_hi,
                        "vital_status_welch_p": vs_p,
                        "vital_status_panel_bh_fdr": np.nan,
                        "vital_status_note": vs_note,
                        "fdr_scope": "",
                    }
                )
                continue

            if n_ev < min_ev or n_pat < max(min_ev + 2, 10):
                rows.append(
                    {
                        "endpoint": ep_u,
                        "signature": sig_name,
                        "signature_group": meta["group"],
                        "status": f"insufficient_events (n={n_pat}, events={n_ev}, censored={n_cens})",
                        "n_patients": n_pat,
                        "n_events": n_ev,
                        "n_censored": n_cens,
                        "n_living": n_living,
                        "n_living_with_time": n_living_with_time,
                        "living_time_completeness": living_completeness,
                        "n_living_missing_time": n_liv_missing_time,
                        "vital_status_n_deceased": vs_n_dec,
                        "vital_status_n_living": vs_n_liv,
                        "vital_status_diff_z_dec_vs_liv": vs_diff,
                        "vital_status_ci95_low": vs_lo,
                        "vital_status_ci95_high": vs_hi,
                        "vital_status_welch_p": vs_p,
                        "vital_status_panel_bh_fdr": np.nan,
                        "vital_status_note": vs_note,
                        "fdr_scope": "",
                    }
                )
                continue

            sub_clin = clin_df.loc[mask].copy()
            t_arr = time_all[mask].to_numpy(dtype=np.float64)
            s_arr = status_all[mask].to_numpy(dtype=np.float64)
            x_arr = sc[mask].to_numpy(dtype=np.float64)

            # Median split KM & log-rank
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

            # Clinical-adjusted Cox PH (age_years_z + sex_male; NEVER fall back to univariate!)
            clin_covs, cov_labels, clin_mask = _build_pediatric_clinical_design(sub_clin)
            a_hr = a_lo = a_hi = a_p = a_ph_rho = a_ph_p = np.nan
            adj_n = adj_ev = np.nan
            a_ok = False
            if not clin_covs.empty and cov_labels and int(clin_mask.sum()) >= max(min_ev + 2, 10):
                t_adj = t_arr[clin_mask]
                s_adj = s_arr[clin_mask]
                ev_adj = int(s_adj.sum())
                if ev_adj >= min_ev:
                    adj_df = pd.concat([uni_df.loc[clin_covs.index], clin_covs], axis=1)
                    a_hr, a_lo, a_hi, a_p, a_ph_rho, a_ph_p, a_ok = _fit_cox_single(t_adj, s_adj, adj_df, "score")
                    if a_ok:
                        adj_n = int(len(clin_covs))
                        adj_ev = ev_adj

            ph_rho = a_ph_rho if a_ok else u_ph_rho
            ph_p = a_ph_p if a_ok else u_ph_p
            ph_ok = bool(ph_p >= 0.05) if np.isfinite(ph_p) else None

            # TME-adjusted Cox PH (+ immune_composite + stromal_caf_ecm) for primary_pathway only
            tme_hr = tme_lo = tme_hi = tme_p = np.nan
            if meta["group"] == "primary_pathway":
                tme_parts: dict[str, pd.Series] = {}
                base_idx = clin_covs.index if (a_ok and not clin_covs.empty) else sub_clin.index
                base_mask = clin_mask if (a_ok and not clin_covs.empty) else np.ones(len(sub_clin), dtype=bool)
                for tme_col in ("immune_composite", "stromal_caf_ecm"):
                    if tme_col in z_df.columns:
                        tv = pd.to_numeric(z_df.loc[base_idx, tme_col], errors="coerce")
                        if tv.notna().all() and float(tv.std(ddof=1)) > 0.0:
                            tme_parts[tme_col] = tv
                if tme_parts:
                    parts_tme = [uni_df.loc[base_idx]]
                    if a_ok and not clin_covs.empty:
                        parts_tme.append(clin_covs)
                    parts_tme.append(pd.DataFrame(tme_parts, index=base_idx))
                    tme_df = pd.concat(parts_tme, axis=1)
                    tme_hr, tme_lo, tme_hi, tme_p, _, _, _ = _fit_cox_single(
                        t_arr[base_mask],
                        s_arr[base_mask],
                        tme_df,
                        "score",
                    )

            rows.append(
                {
                    "endpoint": ep_u,
                    "signature": sig_name,
                    "signature_group": meta["group"],
                    "status": "evaluated" if (u_ok or a_ok) else "cox_failed_to_converge",
                    "n_patients": n_pat,
                    "n_events": n_ev,
                    "n_censored": n_cens,
                    "n_living": n_living,
                    "n_living_with_time": n_living_with_time,
                    "living_time_completeness": living_completeness,
                    "n_living_missing_time": n_liv_missing_time,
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
                    "adj_n": adj_n,
                    "adj_events": adj_ev,
                    "adj_covariates": "+".join(cov_labels) if (a_ok and cov_labels) else "none",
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
                    "vital_status_n_deceased": vs_n_dec,
                    "vital_status_n_living": vs_n_liv,
                    "vital_status_diff_z_dec_vs_liv": vs_diff,
                    "vital_status_ci95_low": vs_lo,
                    "vital_status_ci95_high": vs_hi,
                    "vital_status_welch_p": vs_p,
                    "vital_status_panel_bh_fdr": np.nan,
                    "vital_status_note": vs_note,
                    "fdr_scope": "",
                }
            )

    df = pd.DataFrame(rows, columns=PEDIATRIC_SURVIVAL_OUT_COLS)
    if df.empty:
        return df

    for (ep, grp), idx in df.groupby(["endpoint", "signature_group"]).groups.items():
        grp_idx = df.loc[idx].index
        vs_valid = grp_idx[df.loc[grp_idx, "vital_status_welch_p"].notna()]
        if len(vs_valid) > 0:
            df.loc[vs_valid, "vital_status_panel_bh_fdr"] = _bh_adjust(
                df.loc[vs_valid, "vital_status_welch_p"].to_numpy(dtype=float)
            )
            df.loc[vs_valid, "fdr_scope"] = (
                f"targeted_panel_BH_FDR (TARGET-OS:{ep}:{grp}:vital_status, k={len(vs_valid)})"
            )

        ev_idx = grp_idx[df.loc[grp_idx, "status"] == "evaluated"]
        k = int(len(ev_idx))
        if k > 0:
            df.loc[ev_idx, "panel_bh_fdr_logrank"] = _bh_adjust(df.loc[ev_idx, "logrank_p"].to_numpy(dtype=float))
            df.loc[ev_idx, "panel_bh_fdr_uni"] = _bh_adjust(df.loc[ev_idx, "uni_p"].to_numpy(dtype=float))
            df.loc[ev_idx, "panel_bh_fdr_adj"] = _bh_adjust(df.loc[ev_idx, "adj_p"].to_numpy(dtype=float))
            df.loc[ev_idx, "panel_bh_fdr_tme_adj"] = _bh_adjust(df.loc[ev_idx, "tme_adj_p"].to_numpy(dtype=float))
            df.loc[ev_idx, "fdr_scope"] = f"targeted_panel_BH_FDR (TARGET-OS:{ep}:{grp}, k={k})"

    return _sanitize_finite_df(df)


def compute_pediatric_tme_correlations_table(
    z_df: pd.DataFrame,
    sig_meta: dict[str, dict[str, Any]],
    config: PipelineConfig,
    tcga_tme_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Correlate primary signatures with 5 TME proxies + proliferation_score (skipping self-pair)
    and compare within-cohort Spearman rho against adult TCGA-SARC subtype_adj_beta."""
    _, _, min_corr, _ = _get_pediatric_cfg(config)
    primary_names = [k for k, m in sig_meta.items() if m["group"] == "primary_pathway" and m["n_genes_present"] > 0]
    tme_names = [k for k, m in sig_meta.items() if m["group"] == "tme_proxy" and m["n_genes_present"] > 0]
    tme_targets = tme_names + (["proliferation_score"] if "proliferation_score" in primary_names else [])

    tcga_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    tcga_available = False
    if tcga_tme_path is not None and tcga_tme_path.exists():
        try:
            tdf = pd.read_csv(tcga_tme_path)
            req = {"primary_signature", "tme_or_confounder", "subtype_adj_beta"}
            if req.issubset(tdf.columns):
                for _, r in tdf.iterrows():
                    key = (str(r["primary_signature"]), str(r["tme_or_confounder"]))
                    tcga_lookup[key] = {
                        "spearman_rho": pd.to_numeric(r.get("spearman_rho"), errors="coerce"),
                        "subtype_adj_beta": pd.to_numeric(r.get("subtype_adj_beta"), errors="coerce"),
                        "subtype_adj_p": pd.to_numeric(r.get("subtype_adj_p"), errors="coerce"),
                        "panel_bh_fdr_subtype_adj": pd.to_numeric(r.get("panel_bh_fdr_subtype_adj"), errors="coerce"),
                    }
                tcga_available = bool(tcga_lookup)
        except Exception as exc:
            logger.warning("Could not load TCGA-SARC TME table %s: %s", tcga_tme_path, exc)

    rows: list[dict[str, Any]] = []
    for p_sig in primary_names:
        if p_sig not in z_df.columns:
            continue
        pv = pd.to_numeric(z_df[p_sig], errors="coerce")
        for t_sig in tme_targets:
            if p_sig == t_sig or t_sig not in z_df.columns:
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
            tc = tcga_lookup.get((p_sig, t_sig), {})
            t_rho = float(tc["spearman_rho"]) if tc and np.isfinite(tc["spearman_rho"]) else np.nan
            t_beta = float(tc["subtype_adj_beta"]) if tc and np.isfinite(tc["subtype_adj_beta"]) else np.nan
            t_p = float(tc["subtype_adj_p"]) if tc and np.isfinite(tc["subtype_adj_p"]) else np.nan
            t_q = float(tc["panel_bh_fdr_subtype_adj"]) if tc and np.isfinite(tc["panel_bh_fdr_subtype_adj"]) else np.nan

            if np.isfinite(rho) and np.isfinite(t_beta) and rho != 0.0 and t_beta != 0.0:
                sign_conc: bool | None = bool(np.sign(rho) == np.sign(t_beta))
                diff_eff = float(rho - t_beta)
            else:
                sign_conc = None
                diff_eff = np.nan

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
                    "tcga_sarc_spearman_rho": t_rho,
                    "tcga_sarc_subtype_adj_beta": t_beta,
                    "tcga_sarc_subtype_adj_p": t_p,
                    "tcga_sarc_panel_bh_fdr_subtype_adj": t_q,
                    "sign_concordant_vs_tcga_adj_beta": sign_conc,
                    "effect_diff_rho_minus_tcga_adj_beta": diff_eff,
                    "fdr_scope": "",
                    "comparison_note": _TME_COMPARISON_NOTE,
                }
            )

    df = pd.DataFrame(rows, columns=TME_CORR_OUT_COLS)
    comp_stats: dict[str, Any] = {
        "tcga_reference_available": tcga_available,
        "n_pairs_compared": 0,
        "spearman_rho_vs_tcga_adj_beta": None,
        "spearman_p_vs_tcga_adj_beta": None,
        "sign_concordance_rate": None,
        "n_sign_concordant": 0,
    }
    if not df.empty:
        k = int(len(df))
        df["panel_bh_fdr_spearman"] = _bh_adjust(df["spearman_p"].to_numpy(dtype=float))
        df["fdr_scope"] = f"targeted_panel_BH_FDR (TARGET-OS:tme_corr, k={k})"

        valid_cmp = df["spearman_rho"].notna() & df["tcga_sarc_subtype_adj_beta"].notna()
        if int(valid_cmp.sum()) >= 4:
            n_c, rho_c, _, _, p_c = _spearman_fisher_ci95(
                df.loc[valid_cmp, "spearman_rho"].to_numpy(dtype=np.float64),
                df.loc[valid_cmp, "tcga_sarc_subtype_adj_beta"].to_numpy(dtype=np.float64),
            )
            sc_vals = df.loc[valid_cmp, "sign_concordant_vs_tcga_adj_beta"].dropna().astype(bool)
            n_sc = int(sc_vals.sum())
            comp_stats = {
                "tcga_reference_available": True,
                "n_pairs_compared": int(n_c),
                "spearman_rho_vs_tcga_adj_beta": round(float(rho_c), 4) if np.isfinite(rho_c) else None,
                "spearman_p_vs_tcga_adj_beta": float(p_c) if np.isfinite(p_c) else None,
                "sign_concordance_rate": round(float(n_sc / len(sc_vals)), 4) if len(sc_vals) > 0 else None,
                "n_sign_concordant": n_sc,
            }

    return _sanitize_finite_df(df), comp_stats


def _compute_depmap_os_concordance(
    expr_target_os: pd.DataFrame,
    raw_df_target_os: pd.DataFrame,
    config: PipelineConfig,
    raw_dir: Path,
) -> dict[str, Any]:
    """Compare TARGET-OS patient tumors vs patient-deduplicated DepMap Osteosarcoma lines,
    reporting BOTH `qc_excluded` (excluding ACH-001275 / OSA 1777 SS18::SSX2) and `all_os`."""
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

    req_genes = get_patient_cohort_required_genes(config)
    genes = sorted(set(req_genes) & set(expr_target_os.columns) & set(dm_expr.columns))
    if not genes:
        return {"available": False, "reason": "no_shared_genes"}

    pd_lower = model_df["OncotreePrimaryDisease"].astype(str).str.strip().str.lower()
    os_all_models = model_df[pd_lower.str.contains("osteosarcoma", na=False) & model_df["ModelID"].isin(dm_expr.index)].copy()
    if os_all_models.empty:
        return {"available": False, "reason": "no_depmap_osteosarcoma_models"}

    miss_rate = dm_expr[genes].isna().mean(axis=1)
    t_med = expr_target_os[genes].median(axis=0).to_numpy(dtype=np.float64)

    primary_sigs, tme_sigs = build_signature_definitions(config)
    all_sig_defs = {**primary_sigs, **tme_sigs}

    def _eval_subset(sub_models: pd.DataFrame, excluded_ids: Sequence[str]) -> dict[str, Any]:
        excl_set = set(excluded_ids)
        kept_raw = sub_models[~sub_models["ModelID"].isin(excl_set)].copy()
        n_excl_present = int(sub_models["ModelID"].isin(excl_set).sum())
        if kept_raw.empty:
            return {
                "n_target_os": int(len(expr_target_os)),
                "n_depmap_before_dedup": 0,
                "n_depmap_duplicates_removed": 0,
                "n_depmap": 0,
                "n_excluded_models_present": n_excl_present,
                "excluded_model_ids": list(excluded_ids),
                "n_genes": len(genes),
                "statistic_unit": _DEPMAP_OS_STAT_UNIT,
                "spearman_rho": None,
                "ci95_low": None,
                "ci95_high": None,
                "p": None,
                "signature_mean_spearman_rho": None,
            }

        dedup_df, n_dup = _deduplicate_models(
            kept_raw,
            set(kept_raw["ModelID"].astype(str)),
            miss_rate,
            deduplicate=True,
        )
        d_ids = dedup_df["ModelID"].astype(str).tolist()
        d_med = dm_expr.loc[d_ids, genes].median(axis=0).to_numpy(dtype=np.float64)
        n_g, rho, lo, hi, pval = _spearman_fisher_ci95(t_med, d_med)

        # Signature-level mean log2 expression rank concordance
        t_sig_vals, d_sig_vals = [], []
        for s_name, s_genes in all_sig_defs.items():
            present = [g.upper() for g in s_genes if g.upper() in dm_expr.columns and g.upper() in expr_target_os.columns]
            if not present or s_name not in raw_df_target_os.columns:
                continue
            tv = float(pd.to_numeric(raw_df_target_os[s_name], errors="coerce").mean())
            dv = float(dm_expr.loc[d_ids, present].mean(axis=1).mean())
            if np.isfinite(tv) and np.isfinite(dv):
                t_sig_vals.append(tv)
                d_sig_vals.append(dv)
        sig_rho = None
        if len(t_sig_vals) >= 4:
            _, sr, _, _, _ = _spearman_fisher_ci95(
                np.asarray(t_sig_vals, dtype=np.float64),
                np.asarray(d_sig_vals, dtype=np.float64),
            )
            sig_rho = round(float(sr), 4) if np.isfinite(sr) else None

        return {
            "n_target_os": int(len(expr_target_os)),
            "n_depmap_before_dedup": int(len(kept_raw)),
            "n_depmap_duplicates_removed": int(n_dup),
            "n_depmap": int(len(d_ids)),
            "n_excluded_models_present": n_excl_present,
            "excluded_model_ids": list(excluded_ids),
            "n_genes": int(n_g),
            "statistic_unit": _DEPMAP_OS_STAT_UNIT,
            "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
            "ci95_low": round(float(lo), 4) if np.isfinite(lo) else None,
            "ci95_high": round(float(hi), 4) if np.isfinite(hi) else None,
            "p": float(pval) if np.isfinite(pval) else None,
            "signature_mean_spearman_rho": sig_rho,
            "signature_statistic_unit": "across_signatures_cohort_mean",
            "n_signatures_compared": int(len(t_sig_vals)),
        }

    return {
        "available": True,
        "n_shared_genes": len(genes),
        "deduplicated_by_patient": True,
        "statistic_unit": _DEPMAP_OS_STAT_UNIT,
        "statistic_unit_note": _DEPMAP_OS_STAT_UNIT_NOTE,
        "qc_excluded_reason": QC_EXCLUDED_OS_REASON,
        "platform_note": "TARGET GDC log2(TPM+1) vs DepMap protein-coding log2(TPM+1); rank correlation only.",
        "qc_excluded": _eval_subset(os_all_models, QC_EXCLUDED_OS_MODEL_IDS),
        "all_os": _eval_subset(os_all_models, ()),
    }


def _select_km_signature(survival_df: pd.DataFrame, z_df: pd.DataFrame) -> str | None:
    """Prefer `seleno_core` for KM panel (matching TCGA-SARC Panel C); fallback to `immune_composite`."""
    for cand in ("seleno_core", "immune_composite"):
        if cand in z_df.columns:
            if not survival_df.empty:
                sub = survival_df[(survival_df["endpoint"] == "OS") & (survival_df["signature"] == cand)]
                if not sub.empty and sub.iloc[0]["status"] == "evaluated":
                    return cand
            else:
                return cand
    return None


def plot_pediatric_cohort_summary(
    clin_df: pd.DataFrame,
    z_df: pd.DataFrame,
    pathway_df: pd.DataFrame,
    survival_df: pd.DataFrame,
    tme_corr_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 2x2 summary figure for Track C TARGET-OS pediatric/AYA Osteosarcoma analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.4))

    # Panel A: Within-cohort pathway expression rank (TARGET-OS vs adult TCGA-SARC)
    ax_a = axes[0, 0]
    if pathway_df.empty or pathway_df["target_os_expr_rank"].dropna().empty:
        ax_a.text(0.5, 0.5, "No TARGET-OS pathway data", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_axis_off()
    else:
        pa = pathway_df.sort_values("target_os_expr_rank", ascending=True).reset_index(drop=True)
        y = np.arange(len(pa), dtype=float)
        has_tcga = pa["tcga_sarc_expr_rank"].notna().any()
        if has_tcga:
            for i, r in pa.iterrows():
                if pd.notna(r["target_os_expr_rank"]) and pd.notna(r["tcga_sarc_expr_rank"]):
                    ax_a.plot(
                        [float(r["target_os_expr_rank"]), float(r["tcga_sarc_expr_rank"])],
                        [y[i], y[i]],
                        color="#b0b0b0",
                        lw=1.4,
                        zorder=1,
                    )
            ax_a.scatter(
                pa["tcga_sarc_expr_rank"],
                y,
                color="#1f77b4",
                s=48,
                marker="s",
                zorder=3,
                label="TCGA-SARC (adult, RSEM)",
            )
        ax_a.scatter(
            pa["target_os_expr_rank"],
            y,
            color="#d62728",
            s=52,
            marker="o",
            zorder=4,
            label="TARGET-OS (ped/AYA, TPM)",
        )
        ax_a.set_yticks(y)
        ax_a.set_yticklabels(pa["signature"].tolist(), fontsize=7.8)
        ax_a.invert_yaxis()
        max_r = max(2, int(np.nanmax(pa[["target_os_expr_rank", "tcga_sarc_expr_rank"]].to_numpy(dtype=float))))
        ax_a.set_xlim(0.5, max_r + 0.5)
        ax_a.set_xticks(np.arange(1, max_r + 1, max(1, max_r // 8)))
        ax_a.set_xlabel("Within-cohort expression rank (1 = highest mean log2 expr)", fontsize=8.8)
        ax_a.set_title("A. Pathway Expression Rank: TARGET-OS vs TCGA-SARC\n(Within-cohort ranks; no raw TPM-RSEM subtraction)", fontsize=10.2, fontweight="bold")
        ax_a.grid(axis="x", alpha=0.25, ls=":")
        ax_a.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # Panel B: OS Cox HR forest plot (or exploratory Deceased vs Living when censoring missing)
    ax_b = axes[0, 1]
    sv_ev = (
        survival_df[(survival_df["endpoint"] == "OS") & (survival_df["status"] == "evaluated")]
        if not survival_df.empty
        else pd.DataFrame()
    )
    pref_order = list(PRIMARY_PATHWAY_SIGNATURES.keys()) + ["proliferation_score", "immune_composite", "stromal_caf_ecm"]
    if not sv_ev.empty:
        avail = set(sv_ev["signature"])
        sigs_b = [s for s in pref_order if s in avail]
        sv_idx = sv_ev.set_index("signature")
        yb = np.arange(len(sigs_b), dtype=float)

        has_adj = sv_idx.loc[sigs_b, "adj_hr"].notna().any()
        specs = [("uni_hr", "uni_ci95_low", "uni_ci95_high", -0.17 if has_adj else 0.0, "#7f7f7f", "o", "Univariate OS Cox")]
        if has_adj:
            specs.append(("adj_hr", "adj_ci95_low", "adj_ci95_high", 0.17, "#d62728", "s", "Clinical-adj. OS Cox"))

        for hr_c, lo_c, hi_c, off, color, marker, label in specs:
            xs, ys, lo_e, hi_e = [], [], [], []
            for i, s in enumerate(sigs_b):
                r = sv_idx.loc[s]
                if pd.isna(r[hr_c]):
                    continue
                hr = float(r[hr_c])
                lo = float(r[lo_c]) if pd.notna(r[lo_c]) else hr
                hi = float(r[hi_c]) if pd.notna(r[hi_c]) else hr
                if hr > 0 and lo > 0 and hi > 0:
                    xs.append(hr)
                    ys.append(yb[i] + off)
                    lo_e.append(max(0.0, hr - lo))
                    hi_e.append(max(0.0, hi - hr))
            if xs:
                ax_b.errorbar(xs, ys, xerr=[lo_e, hi_e], fmt=marker, color=color, ecolor=color, capsize=2.5, markersize=5.0, linestyle="none", label=label)

        ax_b.axvline(1.0, color="#444444", ls="--", lw=1.0)
        ax_b.set_xscale("log")
        ax_b.set_yticks(yb)
        ax_b.set_yticklabels(sigs_b, fontsize=7.8)
        ax_b.invert_yaxis()
        ax_b.set_xlabel("Hazard Ratio per 1 SD (95% CI, log scale)", fontsize=8.8)
        cov_entries = [c for c in sv_ev["adj_covariates"].dropna().astype(str).unique() if c and c.lower() != "none"]
        cov_sub = cov_entries[0].replace("+", " + ") if cov_entries else "no covariates available"
        ax_b.set_title(f"B. TARGET-OS Overall Survival Cox PH\n(Adjusted: {cov_sub})", fontsize=10.2, fontweight="bold")
        ax_b.grid(axis="x", alpha=0.25, ls=":")
        ax_b.legend(loc="best", fontsize=7.8, frameon=True, facecolor="white")
    elif (
        not survival_df.empty
        and "vital_status_diff_z_dec_vs_liv" in survival_df.columns
        and survival_df["vital_status_diff_z_dec_vs_liv"].notna().any()
    ):
        sv_vs = survival_df[(survival_df["endpoint"] == "OS") & (survival_df["vital_status_diff_z_dec_vs_liv"].notna())]
        avail = set(sv_vs["signature"])
        sigs_b = [s for s in pref_order if s in avail]
        sv_idx = sv_vs.set_index("signature")
        yb = np.arange(len(sigs_b), dtype=float)
        xs, lo_e, hi_e, colors = [], [], [], []
        for s in sigs_b:
            r = sv_idx.loc[s]
            d = float(r["vital_status_diff_z_dec_vs_liv"])
            lo = float(r["vital_status_ci95_low"]) if pd.notna(r["vital_status_ci95_low"]) else d
            hi = float(r["vital_status_ci95_high"]) if pd.notna(r["vital_status_ci95_high"]) else d
            q = float(r["vital_status_panel_bh_fdr"]) if pd.notna(r["vital_status_panel_bh_fdr"]) else 1.0
            xs.append(d)
            lo_e.append(max(0.0, d - lo))
            hi_e.append(max(0.0, hi - d))
            colors.append("#d62728" if q < 0.05 else "#1f77b4")
        for i in range(len(sigs_b)):
            ax_b.errorbar(xs[i], yb[i], xerr=[[lo_e[i]], [hi_e[i]]], fmt="o", color=colors[i], ecolor=colors[i], capsize=2.5, markersize=5.2)
        ax_b.axvline(0.0, color="#444444", ls="--", lw=1.0)
        ax_b.set_yticks(yb)
        ax_b.set_yticklabels(sigs_b, fontsize=7.8)
        ax_b.invert_yaxis()
        n_d = int(sv_vs["vital_status_n_deceased"].iloc[0])
        n_l = int(sv_vs["vital_status_n_living"].iloc[0])
        ax_b.set_xlabel("Mean z-score diff: Deceased − Living (95% CI)", fontsize=8.6)
        ax_b.set_title(
            f"B. Vital Status Exploratory (n={n_d} Dead vs {n_l} Alive)\n"
            "(KM/Cox suppressed: 0 living patients have OS_MONTHS)",
            fontsize=9.6,
            fontweight="bold",
        )
        ax_b.grid(axis="x", alpha=0.25, ls=":")
    else:
        ax_b.text(0.5, 0.5, "Insufficient OS events for Cox PH", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_axis_off()

    # Panel C: Kaplan-Meier OS curve (only when censored follow-up exists!),
    # otherwise render GDC Age-Censoring Recovery diagnostic (AGE vs -DAYS_TO_BIRTH/365.25).
    ax_c = axes[1, 0]
    km_sig = _select_km_signature(survival_df, z_df)
    km_drawn = False
    if km_sig and not clin_df.empty and {"OS_MONTHS", "OS_STATUS"}.issubset(clin_df.columns):
        t_os = pd.to_numeric(clin_df["OS_MONTHS"], errors="coerce")
        s_os = clin_df["OS_STATUS"].map(_parse_survival_status)
        sc = pd.to_numeric(z_df[km_sig], errors="coerce")
        m = t_os.notna() & (t_os > 0.0) & s_os.isin([0.0, 1.0]) & sc.notna()
        n_cens_km = int((s_os[m] == 0.0).sum())
        if int(m.sum()) >= 10 and n_cens_km > 0:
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
                    rr = survival_df[(survival_df["endpoint"] == "OS") & (survival_df["signature"] == km_sig)]
                    if not rr.empty and rr.iloc[0]["status"] == "evaluated":
                        r0 = rr.iloc[0]
                        lr_txt = f"{float(r0['logrank_p']):.3g}" if pd.notna(r0.get("logrank_p")) else "NA"
                        if pd.notna(r0.get("adj_hr")) and pd.notna(r0.get("adj_ci95_low")) and pd.notna(r0.get("adj_ci95_high")):
                            hr_txt = f"Adj. HR = {float(r0['adj_hr']):.2f} [{float(r0['adj_ci95_low']):.2f}-{float(r0['adj_ci95_high']):.2f}]"
                        elif pd.notna(r0.get("uni_hr")) and pd.notna(r0.get("uni_ci95_low")) and pd.notna(r0.get("uni_ci95_high")):
                            hr_txt = f"Uni. HR = {float(r0['uni_hr']):.2f} [{float(r0['uni_ci95_low']):.2f}-{float(r0['uni_ci95_high']):.2f}]"
                        else:
                            hr_txt = "HR = NA"
                        ann = f"Log-rank p = {lr_txt}\n{hr_txt}"
                if ann:
                    ax_c.text(0.97, 0.96, ann, transform=ax_c.transAxes, ha="right", va="top", fontsize=8.3, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"})
                ax_c.set_ylim(-0.02, 1.04)
                ax_c.set_xlabel("Overall Survival (months)", fontsize=8.8)
                ax_c.set_ylabel("Survival probability", fontsize=8.8)
                ax_c.set_title(f"C. Kaplan-Meier OS: {km_sig}\n(Median split, TARGET-OS)", fontsize=10.2, fontweight="bold")
                ax_c.grid(alpha=0.25, ls=":")
                ax_c.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")
                km_drawn = True
    if not km_drawn and not clin_df.empty and "AGE_YEARS" in clin_df.columns:
        true_age = pd.to_numeric(clin_df["AGE_YEARS"], errors="coerce").dropna()
        raw_age = pd.to_numeric(clin_df["AGE"], errors="coerce").dropna() if "AGE" in clin_df.columns else pd.Series(dtype=float)
        if len(true_age) >= 5:
            bins = np.arange(0, max(36, int(np.ceil(float(true_age.max()) / 2.0) * 2) + 2), 2)
            ax_c.hist(true_age, bins=bins, color="#1f77b4", alpha=0.82, edgecolor="white", label=f"True AGE_YEARS (-DTB/365.25, n={len(true_age)})")
            if len(raw_age) >= 5:
                ax_c.hist(raw_age, bins=bins, color="#d62728", alpha=0.45, edgecolor="white", label=f"Raw GDC AGE (censored <18->18, n={len(raw_age)})")
            med_true = float(true_age.median())
            ax_c.axvline(med_true, color="#0b3d91", ls="--", lw=1.3, label=f"True median = {med_true:.1f} yr")
            n_lt18 = int((true_age < 18.0).sum())
            cens_label = "0 censored living patients"
            if not survival_df.empty and "n_censored" in survival_df.columns and "living_time_completeness" in survival_df.columns:
                c0 = int(pd.to_numeric(survival_df["n_censored"], errors="coerce").dropna().iloc[0]) if survival_df["n_censored"].notna().any() else 0
                comp0 = float(pd.to_numeric(survival_df["living_time_completeness"], errors="coerce").dropna().iloc[0]) if survival_df["living_time_completeness"].notna().any() else 0.0
                if c0 > 0:
                    cens_label = f"incomplete censoring\n(n_cens={c0}, compl={comp0:.0%})"
            ax_c.text(
                0.97,
                0.95,
                f"n < 18 yr = {n_lt18}/{len(true_age)}\nKM OS omitted:\n{cens_label}",
                transform=ax_c.transAxes,
                ha="right",
                va="top",
                fontsize=7.9,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
            )
            ax_c.set_xlabel("Age at diagnosis (years)", fontsize=8.8)
            ax_c.set_ylabel("Number of patients", fontsize=8.8)
            ax_c.set_title("C. Pediatric Age Recovery (GDC Censoring Fix)\n(-DAYS_TO_BIRTH/365.25 vs raw AGE)", fontsize=10.0, fontweight="bold")
            ax_c.grid(axis="y", alpha=0.25, ls=":")
            ax_c.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white")
            km_drawn = True
    if not km_drawn:
        ax_c.text(0.5, 0.5, "Insufficient OS data / censoring time\nfor KM plot", ha="center", va="center", transform=ax_c.transAxes)
        ax_c.set_axis_off()

    # Panel D: TME correlation comparison (TARGET-OS rho vs TCGA-SARC subtype_adj_beta)
    ax_d = axes[1, 1]
    has_cmp = (
        not tme_corr_df.empty
        and tme_corr_df["spearman_rho"].notna().any()
        and tme_corr_df["tcga_sarc_subtype_adj_beta"].notna().any()
    )
    if not has_cmp:
        if not tme_corr_df.empty:
            piv_d = tme_corr_df.pivot(index="primary_signature", columns="tme_or_confounder", values="spearman_rho")
            arr_d = piv_d.to_numpy(dtype=np.float64)
            vmax_d = max(0.5, float(np.nanmax(np.abs(arr_d)))) if np.isfinite(arr_d).any() else 1.0
            im_d = ax_d.imshow(arr_d, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d, aspect="auto")
            ax_d.set_xticks(np.arange(len(piv_d.columns)))
            ax_d.set_xticklabels([str(c) for c in piv_d.columns], rotation=28, ha="right", fontsize=7.8)
            ax_d.set_yticks(np.arange(len(piv_d.index)))
            ax_d.set_yticklabels([str(r) for r in piv_d.index], fontsize=7.8)
            fig.colorbar(im_d, ax=ax_d, fraction=0.04, pad=0.02, label="Spearman rho")
            ax_d.set_title("D. TARGET-OS TME & Proliferation Correlations\n(Spearman rho)", fontsize=10.2, fontweight="bold")
        else:
            ax_d.text(0.5, 0.5, "No TME correlation data", ha="center", va="center", transform=ax_d.transAxes)
            ax_d.set_axis_off()
    else:
        sub_d = tme_corr_df.dropna(subset=["spearman_rho", "tcga_sarc_subtype_adj_beta"]).copy()
        colors_map = {
            "immune_t_cell_cytolytic": "#1f77b4",
            "immune_macrophage_myeloid": "#ff7f0e",
            "immune_ifng_response": "#2ca02c",
            "stromal_caf_ecm": "#d62728",
            "immune_composite": "#9467bd",
            "proliferation_score": "#8c564b",
        }
        for t_grp, gdf in sub_d.groupby("tme_or_confounder"):
            ax_d.scatter(
                gdf["spearman_rho"],
                gdf["tcga_sarc_subtype_adj_beta"],
                color=colors_map.get(str(t_grp), "#555555"),
                s=36,
                alpha=0.82,
                edgecolor="white",
                linewidth=0.4,
                label=str(t_grp),
                zorder=3,
            )
        ax_d.axhline(0.0, color="#777777", ls=":", lw=0.9)
        ax_d.axvline(0.0, color="#777777", ls=":", lw=0.9)
        ax_d.plot([-1.0, 1.0], [-1.0, 1.0], color="#444444", ls="--", lw=0.9, alpha=0.7)
        lim = max(
            0.75,
            min(
                1.08,
                float(np.nanmax(np.abs(sub_d[["spearman_rho", "tcga_sarc_subtype_adj_beta"]].to_numpy(dtype=float)))) + 0.1,
            ),
        )
        ax_d.set_xlim(-lim, lim)
        ax_d.set_ylim(-lim, lim)

        _, rho_c, _, _, _ = _spearman_fisher_ci95(
            sub_d["spearman_rho"].to_numpy(dtype=np.float64),
            sub_d["tcga_sarc_subtype_adj_beta"].to_numpy(dtype=np.float64),
        )
        if np.isfinite(rho_c):
            ax_d.text(
                0.03,
                0.96,
                f"Concordance rho = {rho_c:.2f}\n(k={len(sub_d)} pairs)",
                transform=ax_d.transAxes,
                ha="left",
                va="top",
                fontsize=8.2,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
            )
        ax_d.set_xlabel("TARGET-OS Spearman rho", fontsize=8.8)
        ax_d.set_ylabel("TCGA-SARC subtype-adj. beta (HC3)", fontsize=8.8)
        ax_d.set_title("D. TME Correlations: TARGET-OS vs TCGA-SARC\n(Within-cohort standardized effects)", fontsize=10.2, fontweight="bold")
        ax_d.grid(alpha=0.22, ls=":")
        ax_d.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white", ncol=1)

    fig.tight_layout(pad=2.1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analyze_pediatric_cohort(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Execute Track C pediatric/AYA Osteosarcoma cohort translation (`os_target_gdc`)."""
    base_dir = Path(base_dir).resolve()
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    pw_out = results_dir / "pediatric_target_os_pathway_summary.csv"
    sv_out = results_dir / "pediatric_target_os_survival.csv"
    tm_out = results_dir / "pediatric_target_os_tme_correlations.csv"
    plot_out = results_dir / "pediatric_target_os_summary.png"
    audit_path = proc_dir / "pediatric_cohort_audit.json"

    enabled, _, _, endpoints = _get_pediatric_cfg(config)
    if not enabled:
        return {"enabled": False}

    tb_fn = _get_target_os_filename(config)
    tb_path = raw_dir / tb_fn

    if not tb_path.exists():
        logger.warning("TARGET-OS bundle not found (%s); writing empty Track C outputs.", tb_path)
        pd.DataFrame(columns=PATHWAY_SUMMARY_OUT_COLS).to_csv(pw_out, index=False)
        pd.DataFrame(columns=PEDIATRIC_SURVIVAL_OUT_COLS).to_csv(sv_out, index=False)
        pd.DataFrame(columns=TME_CORR_OUT_COLS).to_csv(tm_out, index=False)
        plot_pediatric_cohort_summary(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            plot_out,
        )
        audit = {
            "enabled": True,
            "source_present": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "expected_source_file": tb_fn,
            "pediatric_scope_note": _PEDIATRIC_SCOPE_NOTE,
            "cross_platform_note": _CROSS_PLATFORM_NOTE,
            "bulk_purity_limitation_note": _BULK_PURITY_LIMITATION_NOTE,
            "age_censoring_note": _AGE_CENSORING_NOTE,
            "n_pathway_rows": 0,
            "n_survival_rows": 0,
            "survival_models_run": 0,
            "n_tme_corr_rows": 0,
            "output_files": {
                "pathway_summary": pw_out.name,
                "survival": sv_out.name,
                "tme_correlations": tm_out.name,
                "summary_plot": plot_out.name,
            },
        }
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return audit

    clin_df, expr_log2, load_meta = load_target_os_bundle(tb_path)
    z_df, raw_df, sig_meta = compute_signature_scores(expr_log2, config)

    tcga_pw_path = results_dir / "patient_tcga_sarc_pathway_scores.csv"
    tcga_tm_path = results_dir / "patient_tcga_sarc_tme_correlations.csv"

    pathway_df, pathway_rank_cmp = compute_pathway_summary_table(raw_df, sig_meta, tcga_pw_path)
    survival_df = compute_pediatric_survival_table(clin_df, z_df, sig_meta, config)
    tme_corr_df, tme_cmp = compute_pediatric_tme_correlations_table(z_df, sig_meta, config, tcga_tm_path)
    depmap_concordance = _compute_depmap_os_concordance(expr_log2, raw_df, config, raw_dir)

    pathway_df.to_csv(pw_out, index=False)
    survival_df.to_csv(sv_out, index=False)
    tme_corr_df.to_csv(tm_out, index=False)
    plot_pediatric_cohort_summary(clin_df, z_df, pathway_df, survival_df, tme_corr_df, plot_out)

    endpoint_summary: dict[str, dict[str, Any]] = {}
    for ep_u in endpoints:
        t_col, s_col = f"{ep_u}_MONTHS", f"{ep_u}_STATUS"
        if t_col in clin_df.columns and s_col in clin_df.columns:
            tv = pd.to_numeric(clin_df[t_col], errors="coerce")
            sv = clin_df[s_col].map(_parse_survival_status)
            has_pos_t = tv.notna() & (tv > 0.0)
            has_nonneg_t = tv.notna() & (tv >= 0.0)
            m = has_pos_t & sv.isin([0.0, 1.0])
            n_ev = int((sv[m] == 1.0).sum())
            n_cens = int((sv[m] == 0.0).sum())
            n_living = int((sv == 0.0).sum())
            n_dec_tot = int((sv == 1.0).sum())
            n_living_with_t = int(((sv == 0.0) & has_nonneg_t).sum())
            n_liv_miss_t = int(n_living - n_living_with_t)
            living_completeness = float(n_living_with_t / n_living) if n_living > 0 else 0.0
            n_stat_miss = int((~sv.isin([0.0, 1.0])).sum())
            censoring_ok = bool(
                n_cens >= MIN_CENSORED_SURVIVAL and living_completeness >= MIN_LIVING_TIME_COMPLETENESS
            )
            n_models_ep = (
                int(((survival_df["endpoint"] == ep_u) & (survival_df["status"] == "evaluated")).sum())
                if not survival_df.empty
                else 0
            )
            if n_cens == 0:
                ep_note: str | None = _NO_CENSORING_SURVIVAL_NOTE
            elif not censoring_ok:
                ep_note = _INCOMPLETE_CENSORING_SURVIVAL_NOTE
            else:
                ep_note = None
            endpoint_summary[ep_u] = {
                "n_valid": int(m.sum()),
                "n_events": n_ev,
                "n_censored": n_cens,
                "n_deceased_total": n_dec_tot,
                "n_living": n_living,
                "n_living_total": n_living,
                "n_living_with_time": n_living_with_t,
                "living_time_completeness": round(living_completeness, 4),
                "n_living_missing_time": n_liv_miss_t,
                "n_status_missing": n_stat_miss,
                "min_censored_required": MIN_CENSORED_SURVIVAL,
                "min_living_time_completeness_required": MIN_LIVING_TIME_COMPLETENESS,
                "censoring_ok": censoring_ok,
                "survival_models_run": n_models_ep,
                "note": ep_note,
            }

    total_survival_models_run = (
        int((survival_df["status"] == "evaluated").sum()) if not survival_df.empty else 0
    )

    audit: dict[str, Any] = {
        "enabled": True,
        "source_present": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "study_id": "os_target_gdc",
        "sha256": compute_sha256(tb_path) if tb_path.is_file() else None,
        "load_meta": load_meta,
        "endpoint_summary": endpoint_summary,
        "survival_models_run": total_survival_models_run,
        "signature_coverage": {
            k: {
                "n_genes_present": v["n_genes_present"],
                "n_genes_total": v["n_genes_total"],
                "genes_missing": v["genes_missing"],
            }
            for k, v in sig_meta.items()
        },
        "pathway_rank_vs_tcga_sarc": pathway_rank_cmp,
        "tme_concordance_vs_tcga_sarc": tme_cmp,
        "depmap_os_concordance": depmap_concordance,
        "n_pathway_rows": int(len(pathway_df)),
        "n_survival_rows": int(len(survival_df)),
        "n_tme_corr_rows": int(len(tme_corr_df)),
        "pediatric_scope_note": _PEDIATRIC_SCOPE_NOTE,
        "cross_platform_note": _CROSS_PLATFORM_NOTE,
        "bulk_purity_limitation_note": _BULK_PURITY_LIMITATION_NOTE,
        "age_censoring_note": _AGE_CENSORING_NOTE,
        "output_files": {
            "pathway_summary": pw_out.name,
            "survival": sv_out.name,
            "tme_correlations": tm_out.name,
            "summary_plot": plot_out.name,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    logger.info(
        "Pediatric TARGET-OS analysis complete: patients=%d, pathway_rows=%d, survival_rows=%d, tme_rows=%d",
        load_meta["n_patients_analyzed"],
        audit["n_pathway_rows"],
        audit["n_survival_rows"],
        audit["n_tme_corr_rows"],
    )
    return audit
