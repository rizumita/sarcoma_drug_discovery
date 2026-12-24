"""Step 4d (Phase 2): DepMap expression (TPM) validation & biomarker stratification."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.analyze_targets import compute_group_statistics
from sarcoma_drug_discovery.config import GeneticBiomarkerSpec, PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import parse_gene_column

logger = logging.getLogger(__name__)

_EXPR_MERGE_COLS = [
    "expr_n_sarcoma",
    "expr_n_control",
    "expr_sarcoma_median_log2tpm",
    "expr_control_median_log2tpm",
    "expr_sarcoma_mean_log2tpm",
    "expr_control_mean_log2tpm",
    "expr_mean_diff_log2tpm",
    "expr_frac_expressed",
    "expr_p_value",
    "expr_fdr",
    "is_expressed_in_sarcoma",
    "expr_validation_status",
    "is_validated_priority_target",
]

_DRUG_META_COLS = [
    "compound_key",
    "drug_name",
    "is_approved",
    "clinical_phase_norm",
    "clinical_repurposing_status",
    "fda_status",
    "pmda_status",
    "is_pan_toxic",
    "moa",
    "target",
    "sec_ic50_sarcoma_median_uM",
    "sec_validated",
]

_GENETIC_OUT_COLS = [
    "biomarker_name",
    "biomarker_gene",
    "biomarker_mode",
    "compound_key",
    "drug_name",
    "is_approved",
    "clinical_phase_norm",
    "clinical_repurposing_status",
    "fda_status",
    "pmda_status",
    "is_pan_toxic",
    "moa",
    "target",
    "n_positive",
    "n_negative",
    "positive_label",
    "negative_label",
    "responder_arm",
    "responder_mean",
    "positive_mean",
    "negative_mean",
    "positive_median",
    "negative_median",
    "mean_diff",
    "median_diff",
    "cohens_d",
    "p_value",
    "mwu_p",
    "fdr",
    "fdr_global",
    "subtype_adj_beta",
    "subtype_adj_p",
    "is_significant_hit",
    "is_exploratory_hit",
    "sec_ic50_sarcoma_median_uM",
    "sec_validated",
]

_EXPR_CORR_OUT_COLS = [
    "biomarker_gene",
    "compound_key",
    "drug_name",
    "is_approved",
    "clinical_phase_norm",
    "clinical_repurposing_status",
    "fda_status",
    "pmda_status",
    "is_pan_toxic",
    "moa",
    "target",
    "n_samples",
    "spearman_rho",
    "spearman_p",
    "spearman_fdr",
    "spearman_fdr_global",
    "pearson_r",
    "pearson_p",
    "sensitivity_direction",
    "responder_mean",
    "high_expr_mean_prism",
    "low_expr_mean_prism",
    "high_minus_low_diff",
    "subtype_adj_beta",
    "subtype_adj_p",
    "is_significant_hit",
    "is_exploratory_hit",
    "sec_ic50_sarcoma_median_uM",
    "sec_validated",
]


def _normalize_entrez_id(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    try:
        fv = float(s)
        if np.isfinite(fv) and fv.is_integer():
            return str(int(fv))
    except ValueError:
        pass
    return s


def load_omics_gene_matrix_with_entrez(
    path: Path,
    genes: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load a DepMap Omics matrix and return (df, entrez_to_symbol map)."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if not header:
        return pd.DataFrame(), {}
    first_col = header[0]

    genes_upper = {g.strip().upper() for g in genes if g and g.strip()} if genes is not None else None
    seen_symbols: set[str] = set()
    selected_raw_cols: list[str] = []
    rename_map: dict[str, str] = {}
    entrez_to_symbol: dict[str, str] = {}
    for col in header[1:]:
        sym, entrez = parse_gene_column(col)
        if not sym:
            continue
        if genes_upper is not None and sym not in genes_upper:
            continue
        if sym in seen_symbols:
            continue
        seen_symbols.add(sym)
        selected_raw_cols.append(col)
        rename_map[col] = sym
        if entrez:
            ent_norm = _normalize_entrez_id(entrez)
            if ent_norm and ent_norm not in entrez_to_symbol:
                entrez_to_symbol[ent_norm] = sym

    if not selected_raw_cols:
        empty = pd.DataFrame()
        empty.index.name = "ModelID"
        return empty, {}

    df = pd.read_csv(
        path,
        usecols=[first_col, *selected_raw_cols],
        index_col=0,
        low_memory=False,
    )
    df.index = df.index.astype(str).str.strip()
    df.index.name = "ModelID"
    df = df.rename(columns=rename_map)
    # Coerce non-numeric entries safely and drop duplicate ModelIDs deterministically if present.
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="first")]
    return df, entrez_to_symbol


def load_omics_gene_matrix(
    path: Path,
    genes: set[str] | None = None,
) -> pd.DataFrame:
    """Load a DepMap Omics matrix (rows=ModelID, cols='SYMBOL (ENTREZ)') with optional column filter."""
    df, _ = load_omics_gene_matrix_with_entrez(path, genes=genes)
    return df


def compute_subtype_adjusted_ols(
    y: np.ndarray,
    x: np.ndarray,
    subtypes: np.ndarray,
) -> tuple[float, float]:
    """Frisch-Waugh-Lovell OLS testing effect of x on y adjusted for subtype fixed effects."""
    y_arr = np.asarray(y, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    sub_arr = np.asarray(subtypes, dtype=object)

    finite = np.isfinite(y_arr) & np.isfinite(x_arr)
    if int(np.sum(finite)) < 4:
        return (np.nan, np.nan)

    y_f = y_arr[finite]
    x_f = x_arr[finite]
    sub_f = np.array([str(s).strip() if pd.notna(s) and str(s).strip() else "Unknown" for s in sub_arr[finite]], dtype=object)

    n = len(y_f)
    uniq_subs = sorted(set(sub_f.tolist()))
    cols = [np.ones(n, dtype=np.float64)]
    for s in uniq_subs[1:]:
        cols.append((sub_f == s).astype(np.float64))
    z_mat = np.column_stack(cols)

    rank = int(np.linalg.matrix_rank(z_mat))
    df = n - rank - 1
    if df <= 1:
        return (np.nan, np.nan)

    x_coef, _, _, _ = np.linalg.lstsq(z_mat, x_f, rcond=None)
    y_coef, _, _, _ = np.linalg.lstsq(z_mat, y_f, rcond=None)
    x_res = x_f - z_mat @ x_coef
    y_res = y_f - z_mat @ y_coef

    ss_x = float(np.dot(x_res, x_res))
    if not np.isfinite(ss_x) or ss_x <= 1e-10:
        return (np.nan, np.nan)

    beta = float(np.dot(x_res, y_res) / ss_x)
    resid = y_res - beta * x_res
    s2 = float(np.dot(resid, resid) / df)
    if not np.isfinite(s2):
        return (np.nan, np.nan)
    if s2 <= 1e-24:
        p_val = 0.0 if abs(beta) > 1e-12 else 1.0
        return (beta, p_val)

    se = float(np.sqrt(s2 / ss_x))
    if not np.isfinite(se) or se <= 0.0:
        return (np.nan, np.nan)
    t_stat = beta / se
    p_val = float(np.clip(2.0 * stats.t.sf(abs(t_stat), df), 0.0, 1.0))
    return (beta, p_val)


def enrich_targets_with_expression(
    target_df: pd.DataFrame,
    expr_df: pd.DataFrame,
    sarcoma_ids: list[str],
    control_ids: list[str],
    config: PipelineConfig,
    *,
    entrez_to_symbol: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Annotate CRISPR target gene tables with mRNA expression validation (idempotent)."""
    clean_df = target_df.drop(
        columns=[c for c in _EXPR_MERGE_COLS if c in target_df.columns], errors="ignore"
    ).copy()

    if clean_df.empty:
        for col in _EXPR_MERGE_COLS:
            clean_df[col] = (
                ""
                if col == "expr_validation_status"
                else (False if col == "is_validated_priority_target" else np.nan)
            )
        return clean_df, {
            "n_targets_total": 0,
            "n_expr_measured": 0,
            "n_matched_by_entrez_fallback": 0,
            "n_priority_total": 0,
            "n_priority_expressed": 0,
            "n_priority_low_or_unexpressed": 0,
            "n_priority_unmeasured": 0,
            "low_or_unexpressed_priority_genes": [],
        }

    b_cfg = config.statistics.biomarkers
    s_ids = [m for m in sarcoma_ids if m in expr_df.index]
    c_ids = [m for m in control_ids if m in expr_df.index]
    gene_syms = clean_df["gene_symbol"].astype(str).str.strip().str.upper()
    if "entrez_id" in clean_df.columns:
        entrez_ids = clean_df["entrez_id"].map(_normalize_entrez_id)
    else:
        entrez_ids = pd.Series("", index=clean_df.index)

    ent_map = entrez_to_symbol or {}
    expr_col_set = set(expr_df.columns)
    resolved_cols: list[str | None] = []
    n_entrez_fallback = 0
    for sym, ent in zip(gene_syms, entrez_ids):
        if sym in expr_col_set:
            resolved_cols.append(sym)
        elif ent and ent in ent_map and ent_map[ent] in expr_col_set:
            resolved_cols.append(ent_map[ent])
            n_entrez_fallback += 1
        else:
            resolved_cols.append(None)

    matched_genes = sorted({c for c in resolved_cols if c is not None})

    stats_by_gene: dict[str, dict[str, Any]] = {}
    if matched_genes and len(s_ids) >= b_cfg.expr_min_samples_sarcoma and len(c_ids) >= b_cfg.expr_min_samples_control:
        expr_sub = expr_df[matched_genes]
        stats_df = compute_group_statistics(
            expr_sub,
            s_ids,
            c_ids,
            min_samples_sarcoma=b_cfg.expr_min_samples_sarcoma,
            min_samples_control=b_cfg.expr_min_samples_control,
            fdr_method=config.statistics.fdr_method,
        )
        if not stats_df.empty:
            tested_genes = stats_df["feature"].astype(str).tolist()
            s_mat = expr_sub.loc[s_ids, tested_genes].to_numpy(dtype=np.float64, copy=False)
            finite_s = np.isfinite(s_mat)
            n_fin_s = np.sum(finite_s, axis=0)
            n_exp_s = np.sum(finite_s & (s_mat >= b_cfg.expressed_tpm_logp1_threshold), axis=0)
            frac_exp = np.where(n_fin_s > 0, n_exp_s / n_fin_s, np.nan)

            for i, row in stats_df.iterrows():
                g = str(row["feature"])
                s_med = float(row["sarcoma_median"]) if pd.notna(row["sarcoma_median"]) else np.nan
                frac = float(frac_exp[i]) if np.isfinite(frac_exp[i]) else np.nan
                is_exp = bool(
                    np.isfinite(s_med)
                    and s_med >= b_cfg.expressed_tpm_logp1_threshold
                    and np.isfinite(frac)
                    and frac >= b_cfg.min_expressed_fraction
                )
                stats_by_gene[g] = {
                    "expr_n_sarcoma": int(row["n_sarcoma"]),
                    "expr_n_control": int(row["n_control"]),
                    "expr_sarcoma_median_log2tpm": s_med,
                    "expr_control_median_log2tpm": float(row["control_median"]),
                    "expr_sarcoma_mean_log2tpm": float(row["sarcoma_mean"]),
                    "expr_control_mean_log2tpm": float(row["control_mean"]),
                    "expr_mean_diff_log2tpm": float(row["mean_diff"]),
                    "expr_frac_expressed": frac,
                    "expr_p_value": float(row["p_value"]),
                    "expr_fdr": float(row["fdr"]),
                    "is_expressed_in_sarcoma": is_exp,
                    "expr_validation_status": "expressed" if is_exp else "low_or_unexpressed",
                }

    records: list[dict[str, Any]] = []
    for res_col, is_pri in zip(resolved_cols, clean_df["is_priority_target"].fillna(False).astype(bool)):
        info = stats_by_gene.get(res_col) if res_col is not None else None
        if info is not None:
            rec = dict(info)
            rec["is_validated_priority_target"] = bool(is_pri and rec["expr_validation_status"] == "expressed")
        else:
            rec = {
                "expr_n_sarcoma": np.nan,
                "expr_n_control": np.nan,
                "expr_sarcoma_median_log2tpm": np.nan,
                "expr_control_median_log2tpm": np.nan,
                "expr_sarcoma_mean_log2tpm": np.nan,
                "expr_control_mean_log2tpm": np.nan,
                "expr_mean_diff_log2tpm": np.nan,
                "expr_frac_expressed": np.nan,
                "expr_p_value": np.nan,
                "expr_fdr": np.nan,
                "is_expressed_in_sarcoma": np.nan,
                "expr_validation_status": "unmeasured",
                "is_validated_priority_target": False,
            }
        records.append(rec)

    expr_block = pd.DataFrame(records, index=clean_df.index)
    enriched = pd.concat([clean_df, expr_block], axis=1)

    pri_mask = enriched["is_priority_target"].fillna(False).astype(bool)
    pri_df = enriched[pri_mask]
    low_pri = pri_df[pri_df["expr_validation_status"] == "low_or_unexpressed"]
    audit = {
        "n_expr_sarcoma_models": int(len(s_ids)),
        "n_expr_control_models": int(len(c_ids)),
        "n_targets_total": int(len(enriched)),
        "n_expr_measured": int((enriched["expr_validation_status"] != "unmeasured").sum()),
        "n_matched_by_entrez_fallback": int(n_entrez_fallback),
        "n_priority_total": int(len(pri_df)),
        "n_priority_expressed": int((pri_df["expr_validation_status"] == "expressed").sum()),
        "n_priority_low_or_unexpressed": int(len(low_pri)),
        "n_priority_unmeasured": int((pri_df["expr_validation_status"] == "unmeasured").sum()),
        "low_or_unexpressed_priority_genes": sorted(low_pri["gene_symbol"].astype(str).tolist()),
    }
    return enriched, audit


def select_clinical_drugs(
    drug_all_df: pd.DataFrame,
    prism_matrix: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter PRISM drug universe to non-withdrawn systemic clinical candidates."""
    if drug_all_df.empty or prism_matrix.empty:
        return pd.DataFrame(), pd.DataFrame()

    b_cfg = config.statistics.biomarkers
    allowed_phases = {p.strip().lower() for p in b_cfg.include_clinical_phases}

    df = drug_all_df.copy()
    is_withdrawn = df["is_withdrawn"].fillna(False).astype(bool) if "is_withdrawn" in df.columns else pd.Series(False, index=df.index)
    is_topical = (
        df["is_topical_or_non_systemic"].fillna(False).astype(bool)
        if "is_topical_or_non_systemic" in df.columns
        else pd.Series(False, index=df.index)
    )
    is_pan_toxic = (
        df["is_pan_toxic"].fillna(False).astype(bool)
        if "is_pan_toxic" in df.columns
        else pd.Series(False, index=df.index)
    )
    is_approved = (
        df["is_approved"].fillna(False).astype(bool)
        if "is_approved" in df.columns
        else pd.Series(False, index=df.index)
    )
    phase_norm = (
        df["clinical_phase_norm"].fillna("").astype(str).str.strip().str.lower()
        if "clinical_phase_norm" in df.columns
        else pd.Series("", index=df.index)
    )
    in_matrix = df["compound_key"].astype(str).isin(set(prism_matrix.columns))

    mask = (~is_withdrawn) & (~is_topical) & (is_approved | phase_norm.isin(allowed_phases)) & in_matrix
    if b_cfg.exclude_pan_toxic:
        mask = mask & (~is_pan_toxic)

    filtered_meta = df[mask].drop_duplicates(subset=["compound_key"]).reset_index(drop=True)
    if filtered_meta.empty:
        return filtered_meta, pd.DataFrame()

    selected_keys = filtered_meta["compound_key"].astype(str).tolist()
    return filtered_meta, prism_matrix[selected_keys].copy()


def _lookup_gene_val(df: pd.DataFrame | None, model_id: str, gene: str) -> float:
    if df is None or df.empty or gene not in df.columns or model_id not in df.index:
        return np.nan
    val = df.at[model_id, gene]
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return np.nan
    return fv if np.isfinite(fv) else np.nan


def build_genetic_biomarker_status(
    spec: GeneticBiomarkerSpec,
    model_ids: list[str],
    *,
    mut_damaging_df: pd.DataFrame | None,
    mut_hotspot_df: pd.DataFrame | None,
    cn_df: pd.DataFrame | None,
    config: PipelineConfig,
) -> pd.Series:
    """Call binary genetic biomarker status with strict missing-data handling."""
    b_cfg = config.statistics.biomarkers
    gene = spec.gene.strip().upper()
    has_dam = mut_damaging_df is not None and not mut_damaging_df.empty and gene in mut_damaging_df.columns
    has_hot = mut_hotspot_df is not None and not mut_hotspot_df.empty and gene in mut_hotspot_df.columns
    has_cn = cn_df is not None and not cn_df.empty and gene in cn_df.columns

    calls: dict[str, Any] = {}
    for mid in model_ids:
        dam_v = _lookup_gene_val(mut_damaging_df, mid, gene) if has_dam else np.nan
        hot_v = _lookup_gene_val(mut_hotspot_df, mid, gene) if has_hot else np.nan
        cn_v = _lookup_gene_val(cn_df, mid, gene) if has_cn else np.nan

        if spec.mode == "cn_amp":
            if not np.isfinite(cn_v):
                calls[mid] = np.nan
            else:
                calls[mid] = bool(cn_v >= b_cfg.cn_amp_threshold)
        elif spec.mode == "cn_del":
            if not np.isfinite(cn_v):
                calls[mid] = np.nan
            else:
                calls[mid] = bool(cn_v <= b_cfg.cn_del_threshold)
        elif spec.mode == "mut_only":
            if (np.isfinite(dam_v) and dam_v > 0.0) or (np.isfinite(hot_v) and hot_v > 0.0):
                calls[mid] = True
            elif has_dam:
                calls[mid] = False if (np.isfinite(dam_v) and dam_v == 0.0) else np.nan
            elif has_hot:
                calls[mid] = False if (np.isfinite(hot_v) and hot_v == 0.0) else np.nan
            else:
                calls[mid] = np.nan
        elif spec.mode == "mut_or_del":
            is_pos = (
                (np.isfinite(dam_v) and dam_v > 0.0)
                or (np.isfinite(hot_v) and hot_v > 0.0)
                or (np.isfinite(cn_v) and cn_v <= b_cfg.cn_del_threshold)
            )
            if is_pos:
                calls[mid] = True
            else:
                mut_known_neg = False
                if has_dam:
                    mut_known_neg = np.isfinite(dam_v) and dam_v == 0.0
                elif has_hot:
                    mut_known_neg = np.isfinite(hot_v) and hot_v == 0.0

                cn_known_neg = (not has_cn) or (np.isfinite(cn_v) and cn_v > b_cfg.cn_del_threshold)
                if (has_dam or has_hot or has_cn) and mut_known_neg and cn_known_neg:
                    calls[mid] = False
                elif (not has_dam and not has_hot) and has_cn and np.isfinite(cn_v) and cn_v > b_cfg.cn_del_threshold:
                    calls[mid] = False
                else:
                    calls[mid] = np.nan
        else:
            calls[mid] = np.nan

    return pd.Series(calls, index=model_ids, dtype=object)


def _extract_drug_meta_map(drug_meta_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    meta_map: dict[str, dict[str, Any]] = {}
    for _, row in drug_meta_df.iterrows():
        ck = str(row["compound_key"])
        meta_map[ck] = {col: row.get(col, np.nan) for col in _DRUG_META_COLS if col != "compound_key"}
    return meta_map


def analyze_genetic_biomarker_drugs(
    prism_clin_matrix: pd.DataFrame,
    drug_meta_df: pd.DataFrame,
    sarcoma_ids: list[str],
    subtype_map: dict[str, str],
    *,
    mut_damaging_df: pd.DataFrame | None,
    mut_hotspot_df: pd.DataFrame | None,
    cn_df: pd.DataFrame | None,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run binary genetic biomarker stratification across clinical drugs in sarcoma lines."""
    b_cfg = config.statistics.biomarkers
    if prism_clin_matrix.empty or drug_meta_df.empty or not sarcoma_ids:
        return pd.DataFrame(columns=_GENETIC_OUT_COLS), {}

    s_ids = [m for m in sarcoma_ids if m in prism_clin_matrix.index]
    meta_map = _extract_drug_meta_map(drug_meta_df)
    all_chunks: list[pd.DataFrame] = []
    bm_audit: dict[str, Any] = {}

    for spec in b_cfg.genetic_biomarkers:
        status = build_genetic_biomarker_status(
            spec,
            s_ids,
            mut_damaging_df=mut_damaging_df,
            mut_hotspot_df=mut_hotspot_df,
            cn_df=cn_df,
            config=config,
        )
        pos_ids = [m for m in s_ids if status.get(m) is True]
        neg_ids = [m for m in s_ids if status.get(m) is False]
        uncalled = len(s_ids) - len(pos_ids) - len(neg_ids)

        pos_sub_counts = (
            pd.Series([subtype_map.get(m, "Unknown") for m in pos_ids]).value_counts().to_dict()
            if pos_ids
            else {}
        )
        neg_sub_counts = (
            pd.Series([subtype_map.get(m, "Unknown") for m in neg_ids]).value_counts().to_dict()
            if neg_ids
            else {}
        )
        bm_audit[spec.name] = {
            "gene": spec.gene,
            "mode": spec.mode,
            "n_positive": int(len(pos_ids)),
            "n_negative": int(len(neg_ids)),
            "n_uncalled": int(uncalled),
            "positive_subtypes": {str(k): int(v) for k, v in pos_sub_counts.items()},
            "negative_subtypes": {str(k): int(v) for k, v in neg_sub_counts.items()},
            "tested": False,
            "n_drugs_tested": 0,
            "n_significant_hits": 0,
            "n_exploratory_hits": 0,
        }

        if len(pos_ids) < b_cfg.min_group_size or len(neg_ids) < b_cfg.min_group_size:
            logger.info(
                "Genetic biomarker [%s]: skipped (pos=%d, neg=%d < min_group_size=%d)",
                spec.name,
                len(pos_ids),
                len(neg_ids),
                b_cfg.min_group_size,
            )
            continue

        stats_df = compute_group_statistics(
            prism_clin_matrix,
            pos_ids,
            neg_ids,
            min_samples_sarcoma=b_cfg.min_group_size,
            min_samples_control=b_cfg.min_group_size,
            fdr_method=config.statistics.fdr_method,
        )
        if stats_df.empty:
            continue

        # Precompute aligned subtype labels & binary biomarker vector for FWL adjustment.
        ordered_ids = pos_ids + neg_ids
        x_vec = np.array([1.0] * len(pos_ids) + [0.0] * len(neg_ids), dtype=np.float64)
        sub_vec = np.array([subtype_map.get(m, "Unknown") for m in ordered_ids], dtype=object)
        sub_mat = prism_clin_matrix.loc[ordered_ids, stats_df["feature"].tolist()].to_numpy(
            dtype=np.float64, copy=False
        )

        adj_betas = np.full(len(stats_df), np.nan, dtype=np.float64)
        adj_ps = np.full(len(stats_df), np.nan, dtype=np.float64)
        for j in range(len(stats_df)):
            b, p = compute_subtype_adjusted_ols(sub_mat[:, j], x_vec, sub_vec)
            adj_betas[j] = b
            adj_ps[j] = p

        chunk = pd.DataFrame(
            {
                "biomarker_name": spec.name,
                "biomarker_gene": spec.gene.strip().upper(),
                "biomarker_mode": spec.mode,
                "compound_key": stats_df["feature"].astype(str),
                "n_positive": stats_df["n_sarcoma"].astype(int),
                "n_negative": stats_df["n_control"].astype(int),
                "positive_label": spec.positive_label,
                "negative_label": spec.negative_label,
                "responder_arm": np.where(
                    stats_df["mean_diff"] < 0.0, spec.positive_label, spec.negative_label
                ),
                "responder_mean": np.where(
                    stats_df["mean_diff"] < 0.0, stats_df["sarcoma_mean"], stats_df["control_mean"]
                ),
                "positive_mean": stats_df["sarcoma_mean"],
                "negative_mean": stats_df["control_mean"],
                "positive_median": stats_df["sarcoma_median"],
                "negative_median": stats_df["control_median"],
                "mean_diff": stats_df["mean_diff"],
                "median_diff": stats_df["median_diff"],
                "cohens_d": stats_df["cohens_d"],
                "p_value": stats_df["p_value"],
                "mwu_p": stats_df["mwu_p"],
                "fdr": stats_df["fdr"],
                "subtype_adj_beta": adj_betas,
                "subtype_adj_p": adj_ps,
            }
        )
        chunk["is_significant_hit"] = (
            (chunk["fdr"] < config.statistics.fdr_threshold)
            & (chunk["mwu_p"] < config.statistics.exploratory_p_threshold)
            & (chunk["mean_diff"].abs() >= b_cfg.binary_mean_diff_abs_min)
            & (chunk["responder_mean"] <= b_cfg.responder_mean_max)
        )
        chunk["is_exploratory_hit"] = (
            (~chunk["is_significant_hit"])
            & (chunk["p_value"] < config.statistics.exploratory_p_threshold)
            & (chunk["mean_diff"].abs() >= b_cfg.binary_mean_diff_abs_min)
            & (chunk["responder_mean"] <= b_cfg.responder_mean_max)
        )

        # Attach drug metadata
        meta_rows = [meta_map.get(ck, {}) for ck in chunk["compound_key"]]
        meta_block = pd.DataFrame(meta_rows, index=chunk.index)
        chunk = pd.concat([chunk, meta_block], axis=1)

        bm_audit[spec.name].update(
            {
                "tested": True,
                "n_drugs_tested": int(len(chunk)),
                "n_significant_hits": int(chunk["is_significant_hit"].sum()),
                "n_exploratory_hits": int(chunk["is_exploratory_hit"].sum()),
            }
        )
        all_chunks.append(chunk)

    if not all_chunks:
        return pd.DataFrame(columns=_GENETIC_OUT_COLS), bm_audit

    combined = pd.concat(all_chunks, ignore_index=True)
    p_all = pd.to_numeric(combined["p_value"], errors="coerce").fillna(1.0).clip(0.0, 1.0).to_numpy()
    _, fdr_global, _, _ = multipletests(p_all, method=config.statistics.fdr_method)
    combined["fdr_global"] = fdr_global

    for col in _GENETIC_OUT_COLS:
        if col not in combined.columns:
            combined[col] = np.nan

    combined["_abs_diff"] = combined["mean_diff"].abs()
    combined["_is_app_sort"] = combined["is_approved"].fillna(False).astype(bool)
    combined = (
        combined.sort_values(
            by=["is_significant_hit", "_is_app_sort", "fdr", "p_value", "_abs_diff", "drug_name"],
            ascending=[False, False, True, True, False, True],
            na_position="last",
        )
        .drop(columns=["_abs_diff", "_is_app_sort"])
        .reset_index(drop=True)
    )
    return combined[_GENETIC_OUT_COLS], bm_audit


def analyze_expression_biomarker_drugs(
    expr_df: pd.DataFrame,
    prism_clin_matrix: pd.DataFrame,
    drug_meta_df: pd.DataFrame,
    sarcoma_ids: list[str],
    subtype_map: dict[str, str],
    config: PipelineConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Correlate continuous mRNA expression of curated biomarkers with clinical drug sensitivity."""
    b_cfg = config.statistics.biomarkers
    if expr_df.empty or prism_clin_matrix.empty or drug_meta_df.empty or not sarcoma_ids:
        return pd.DataFrame(columns=_EXPR_CORR_OUT_COLS), {}

    s_ids = [m for m in sarcoma_ids if m in prism_clin_matrix.index and m in expr_df.index]
    meta_map = _extract_drug_meta_map(drug_meta_df)
    drug_cols = prism_clin_matrix.columns.tolist()
    y_mat = prism_clin_matrix.loc[s_ids, drug_cols].to_numpy(dtype=np.float64, copy=False) if s_ids else np.empty((0, 0))
    sub_vec = np.array([subtype_map.get(m, "Unknown") for m in s_ids], dtype=object)

    all_chunks: list[pd.DataFrame] = []
    bm_audit: dict[str, Any] = {}

    for raw_gene in b_cfg.expression_biomarkers:
        gene = raw_gene.strip().upper()
        if not gene or gene not in expr_df.columns:
            bm_audit[gene] = {
                "present_in_expr": False,
                "n_sarcoma_models": 0,
                "median_log2tpm": None,
                "n_drugs_tested": 0,
                "n_significant_hits": 0,
                "n_exploratory_hits": 0,
            }
            continue

        x_full = pd.to_numeric(expr_df.loc[s_ids, gene], errors="coerce").to_numpy(dtype=np.float64)
        fin_x = np.isfinite(x_full)
        n_fin_x = int(np.sum(fin_x))
        med_x = float(np.median(x_full[fin_x])) if n_fin_x > 0 else None

        bm_audit[gene] = {
            "present_in_expr": True,
            "n_sarcoma_models": n_fin_x,
            "median_log2tpm": med_x,
            "n_drugs_tested": 0,
            "n_significant_hits": 0,
            "n_exploratory_hits": 0,
        }

        if n_fin_x < b_cfg.min_corr_samples or float(np.ptp(x_full[fin_x])) <= 1e-12:
            logger.info("Expression biomarker [%s]: skipped (n=%d or zero variance)", gene, n_fin_x)
            continue

        rows: list[dict[str, Any]] = []
        sp_ps: list[float] = []
        for j, ck in enumerate(drug_cols):
            y_full = y_mat[:, j]
            mask = fin_x & np.isfinite(y_full)
            n_pair = int(np.sum(mask))
            if n_pair < b_cfg.min_corr_samples:
                continue
            x = x_full[mask]
            y = y_full[mask]
            if float(np.ptp(x)) <= 1e-12 or float(np.ptp(y)) <= 1e-12:
                continue

            sp_res = stats.spearmanr(x, y)
            rho = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else np.nan
            sp_p = float(sp_res.pvalue) if np.isfinite(sp_res.pvalue) else 1.0
            sp_p = min(max(sp_p, 0.0), 1.0)
            if not np.isfinite(rho):
                continue

            pe_res = stats.pearsonr(x, y)
            pr = float(pe_res.statistic) if np.isfinite(pe_res.statistic) else np.nan
            pe_p = float(pe_res.pvalue) if np.isfinite(pe_res.pvalue) else 1.0
            pe_p = min(max(pe_p, 0.0), 1.0)

            med_split = float(np.median(x))
            hi = x >= med_split
            lo = ~hi
            if int(np.sum(hi)) > 0 and int(np.sum(lo)) > 0:
                hi_mean = float(np.mean(y[hi]))
                lo_mean = float(np.mean(y[lo]))
                hi_lo_diff = hi_mean - lo_mean
            else:
                hi_mean = np.nan
                lo_mean = np.nan
                hi_lo_diff = np.nan

            adj_beta, adj_p = compute_subtype_adjusted_ols(y, x, sub_vec[mask])

            sp_ps.append(sp_p)
            row_dict: dict[str, Any] = {
                "biomarker_gene": gene,
                "compound_key": ck,
                "n_samples": n_pair,
                "spearman_rho": rho,
                "spearman_p": sp_p,
                "spearman_fdr": 1.0,
                "pearson_r": pr,
                "pearson_p": pe_p,
                "sensitivity_direction": "high_expr_sensitive" if rho < 0.0 else "low_expr_sensitive",
                "responder_mean": hi_mean if rho < 0.0 else lo_mean,
                "high_expr_mean_prism": hi_mean,
                "low_expr_mean_prism": lo_mean,
                "high_minus_low_diff": hi_lo_diff,
                "subtype_adj_beta": adj_beta,
                "subtype_adj_p": adj_p,
            }
            row_dict.update(meta_map.get(ck, {}))
            rows.append(row_dict)

        if not rows:
            continue

        _, fdrs, _, _ = multipletests(sp_ps, method=config.statistics.fdr_method)
        chunk = pd.DataFrame(rows)
        chunk["spearman_fdr"] = fdrs
        chunk["is_significant_hit"] = (
            (chunk["spearman_fdr"] < config.statistics.fdr_threshold)
            & (chunk["spearman_rho"].abs() >= b_cfg.corr_rho_abs_min)
            & (chunk["high_minus_low_diff"].abs() >= b_cfg.corr_high_low_diff_abs_min)
            & (chunk["responder_mean"] <= b_cfg.responder_mean_max)
        )
        chunk["is_exploratory_hit"] = (
            (~chunk["is_significant_hit"])
            & (chunk["spearman_p"] < config.statistics.exploratory_p_threshold)
            & (chunk["spearman_rho"].abs() >= b_cfg.corr_rho_abs_min)
            & (chunk["high_minus_low_diff"].abs() >= b_cfg.corr_high_low_diff_abs_min)
            & (chunk["responder_mean"] <= b_cfg.responder_mean_max)
        )

        bm_audit[gene].update(
            {
                "n_drugs_tested": int(len(chunk)),
                "n_significant_hits": int(chunk["is_significant_hit"].sum()),
                "n_exploratory_hits": int(chunk["is_exploratory_hit"].sum()),
            }
        )
        all_chunks.append(chunk)

    if not all_chunks:
        return pd.DataFrame(columns=_EXPR_CORR_OUT_COLS), bm_audit

    combined = pd.concat(all_chunks, ignore_index=True)
    p_all = pd.to_numeric(combined["spearman_p"], errors="coerce").fillna(1.0).clip(0.0, 1.0).to_numpy()
    _, fdr_global, _, _ = multipletests(p_all, method=config.statistics.fdr_method)
    combined["spearman_fdr_global"] = fdr_global

    for col in _EXPR_CORR_OUT_COLS:
        if col not in combined.columns:
            combined[col] = np.nan

    combined["_abs_rho"] = combined["spearman_rho"].abs()
    combined["_is_app_sort"] = combined["is_approved"].fillna(False).astype(bool)
    combined = (
        combined.sort_values(
            by=["is_significant_hit", "_is_app_sort", "spearman_fdr", "spearman_p", "_abs_rho", "drug_name"],
            ascending=[False, False, True, True, False, True],
            na_position="last",
        )
        .drop(columns=["_abs_rho", "_is_app_sort"])
        .reset_index(drop=True)
    )
    return combined[_EXPR_CORR_OUT_COLS], bm_audit


def run_analyze_biomarkers(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Run Step 4d expression validation & biomarker stratification if omics files exist."""
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    files_cfg = config.data.files
    expr_path = raw_dir / files_cfg.omics_expression.filename if files_cfg.omics_expression.filename else None
    dam_path = raw_dir / files_cfg.omics_mutations_damaging.filename if files_cfg.omics_mutations_damaging.filename else None
    hot_path = raw_dir / files_cfg.omics_mutations_hotspot.filename if files_cfg.omics_mutations_hotspot.filename else None
    cn_path = raw_dir / files_cfg.omics_cn.filename if files_cfg.omics_cn.filename else None

    has_expr = expr_path is not None and expr_path.exists()
    has_dam = dam_path is not None and dam_path.exists()
    has_hot = hot_path is not None and hot_path.exists()
    has_cn = cn_path is not None and cn_path.exists()

    if not any([has_expr, has_dam, has_hot, has_cn]):
        logger.info("No DepMap omics expression/mutation/CN files configured or present; skipping step 'biomarkers'.")
        return {}

    summary = json.loads((proc_dir / "preprocess_summary.json").read_text(encoding="utf-8"))
    b_cfg = config.statistics.biomarkers

    input_files_audit: dict[str, dict[str, str]] = {}
    for key, p, exists in (
        ("omics_expression", expr_path, has_expr),
        ("omics_mutations_damaging", dam_path, has_dam),
        ("omics_mutations_hotspot", hot_path, has_hot),
        ("omics_cn", cn_path, has_cn),
    ):
        if exists and p is not None:
            input_files_audit[key] = {"filename": p.name, "sha256": compute_sha256(p)}

    # Load subtype map from Model.csv for FWL confounding adjustment.
    model_path = raw_dir / str(files_cfg.model.filename)
    subtype_map: dict[str, str] = {}
    if model_path.exists():
        m_df = pd.read_csv(model_path, usecols=lambda c: c in {"ModelID", "OncotreePrimaryDisease"}, low_memory=False)
        for _, r in m_df.iterrows():
            mid = str(r.get("ModelID", "")).strip()
            dis = str(r.get("OncotreePrimaryDisease", "")).strip() if pd.notna(r.get("OncotreePrimaryDisease")) else ""
            if mid:
                subtype_map[mid] = dis or "Unknown"

    expr_df: pd.DataFrame | None = None
    expr_entrez_map: dict[str, str] = {}
    target_expr_audit: dict[str, Any] = {}
    if has_expr and expr_path is not None:
        logger.info("Loading expression matrix: %s", expr_path.name)
        expr_df, expr_entrez_map = load_omics_gene_matrix_with_entrez(expr_path, genes=None)
        crispr_cohort = summary["cohorts"]["crispr"]
        control_ids = crispr_cohort["control_ids"]
        for slug, sub_info in crispr_cohort["subtypes"].items():
            t_path = results_dir / f"target_genes_{slug}.csv"
            if not t_path.exists():
                continue
            t_df = pd.read_csv(t_path)
            enriched, t_audit = enrich_targets_with_expression(
                t_df,
                expr_df,
                sub_info["model_ids"],
                control_ids,
                config,
                entrez_to_symbol=expr_entrez_map,
            )
            enriched.to_csv(t_path, index=False)
            target_expr_audit[slug] = t_audit
            logger.info(
                "Expression validation [%s]: priority expressed=%d/%d (low/unexpressed=%d, unmeasured=%d, entrez_fallback=%d)",
                slug,
                t_audit["n_priority_expressed"],
                t_audit["n_priority_total"],
                t_audit["n_priority_low_or_unexpressed"],
                t_audit["n_priority_unmeasured"],
                t_audit["n_matched_by_entrez_fallback"],
            )

    # Load PRISM clinical drug universe for pan_sarcoma biomarker stratification.
    prism_cohort = summary["cohorts"]["prism"]
    pan_info = prism_cohort["subtypes"].get("pan_sarcoma")
    drug_all_path = results_dir / "drug_candidates_all_pan_sarcoma.csv"
    prism_mat_path = proc_dir / "prism_matrix.csv"

    n_clinical_drugs = 0
    n_prism_sarc = 0
    expr_bm_audit: dict[str, Any] = {}
    genetic_bm_audit: dict[str, Any] = {}

    if pan_info and drug_all_path.exists() and prism_mat_path.exists():
        sarc_prism_ids = list(pan_info["model_ids"])
        n_prism_sarc = len(sarc_prism_ids)
        drug_all_df = pd.read_csv(drug_all_path)
        prism_matrix = pd.read_csv(prism_mat_path, index_col=0)
        prism_matrix.index = prism_matrix.index.astype(str).str.strip()
        drug_meta_df, prism_clin_matrix = select_clinical_drugs(drug_all_df, prism_matrix, config)
        n_clinical_drugs = int(len(drug_meta_df))
        logger.info("Biomarker clinical drug universe: %d drugs across %d pan_sarcoma PRISM lines", n_clinical_drugs, n_prism_sarc)

        # Part B1: Genetic stratification
        if has_dam or has_hot or has_cn:
            gen_genes = {spec.gene.strip().upper() for spec in b_cfg.genetic_biomarkers}
            mut_dam_df = load_omics_gene_matrix(dam_path, genes=gen_genes) if (has_dam and dam_path is not None) else None
            mut_hot_df = load_omics_gene_matrix(hot_path, genes=gen_genes) if (has_hot and hot_path is not None) else None
            cn_df = load_omics_gene_matrix(cn_path, genes=gen_genes) if (has_cn and cn_path is not None) else None

            genetic_df, genetic_bm_audit = analyze_genetic_biomarker_drugs(
                prism_clin_matrix,
                drug_meta_df,
                sarc_prism_ids,
                subtype_map,
                mut_damaging_df=mut_dam_df,
                mut_hotspot_df=mut_hot_df,
                cn_df=cn_df,
                config=config,
            )
            genetic_df.to_csv(results_dir / "biomarker_genetic_drug_stratification.csv", index=False)
            logger.info(
                "Genetic stratification complete: %d rows (sig=%d, exploratory=%d)",
                len(genetic_df),
                int(genetic_df["is_significant_hit"].sum()) if not genetic_df.empty else 0,
                int(genetic_df["is_exploratory_hit"].sum()) if not genetic_df.empty else 0,
            )

        # Part B2: Continuous expression correlations
        if expr_df is not None:
            expr_corr_df, expr_bm_audit = analyze_expression_biomarker_drugs(
                expr_df,
                prism_clin_matrix,
                drug_meta_df,
                sarc_prism_ids,
                subtype_map,
                config,
            )
            expr_corr_df.to_csv(results_dir / "biomarker_expression_drug_correlations.csv", index=False)
            logger.info(
                "Expression biomarker correlation complete: %d rows (sig=%d, exploratory=%d)",
                len(expr_corr_df),
                int(expr_corr_df["is_significant_hit"].sum()) if not expr_corr_df.empty else 0,
                int(expr_corr_df["is_exploratory_hit"].sum()) if not expr_corr_df.empty else 0,
            )

    audit_payload: dict[str, Any] = {
        "input_files": input_files_audit,
        "parameters": {
            "expressed_tpm_logp1_threshold": b_cfg.expressed_tpm_logp1_threshold,
            "min_expressed_fraction": b_cfg.min_expressed_fraction,
            "cn_amp_threshold": b_cfg.cn_amp_threshold,
            "cn_del_threshold": b_cfg.cn_del_threshold,
            "min_group_size": b_cfg.min_group_size,
            "min_corr_samples": b_cfg.min_corr_samples,
            "binary_mean_diff_abs_min": b_cfg.binary_mean_diff_abs_min,
            "responder_mean_max": b_cfg.responder_mean_max,
            "corr_rho_abs_min": b_cfg.corr_rho_abs_min,
            "corr_high_low_diff_abs_min": b_cfg.corr_high_low_diff_abs_min,
            "include_clinical_phases": b_cfg.include_clinical_phases,
            "exclude_pan_toxic": b_cfg.exclude_pan_toxic,
        },
        "n_prism_pan_sarcoma_models": n_prism_sarc,
        "n_clinical_drugs_universe": n_clinical_drugs,
        "target_expression_validation": target_expr_audit,
        "genetic_biomarkers": genetic_bm_audit,
        "expression_biomarkers": expr_bm_audit,
    }
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "biomarker_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit_payload
