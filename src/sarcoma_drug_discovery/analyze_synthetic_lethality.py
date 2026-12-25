"""Track A: Genetic synthetic lethality and drug-resistance combination targets."""

from __future__ import annotations

import json
import logging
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
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.analyze_biomarkers import (
    build_genetic_biomarker_status,
    load_omics_gene_matrix,
)
from sarcoma_drug_discovery.analyze_confounders import (
    _reduce_full_rank,
    build_model_covariates,
    compute_proliferation_score,
    fit_ols_hc3_batch,
)
from sarcoma_drug_discovery.analyze_external_validation import (
    _aggregate_auc_matrix,
    _canonical_drug_name,
    _norm_alnum,
    classify_external_cohorts,
    load_ctrp_v2_table,
    load_gdsc_table,
    map_external_to_depmap,
)
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import parse_gene_column

logger = logging.getLogger(__name__)

QC_CONTAMINANT_MODEL_ID = "ACH-001275"
SMALL_SAMPLE_ALT_THRESHOLD = 8
HIGH_LEVERAGE_THRESHOLD = 0.8

DEFAULT_FOCAL_PRISM_DRUGS: tuple[str, ...] = (
    "DOXORUBICIN",
    "TALAZOPARIB",
    "TRIFLURIDINE",
    "MELPHALAN",
    "TOPOTECAN",
)
DEFAULT_FOCAL_CTRP_DRUGS: tuple[str, ...] = (
    "RSL3",
    "ML210",
    "ERASTIN",
)
DEFAULT_FOCAL_GDSC_DRUGS: tuple[str, ...] = (
    "TALAZOPARIB",
    "OLAPARIB",
    "TOPOTECAN",
    "METHOTREXATE",
)

RESISTANCE_EXPRESSION_MARKERS: tuple[str, ...] = (
    "ABCB1",
    "ABCG2",
    "SLC7A11",
    "GPX4",
    "AIFM2",
    "ACSL4",
    "NFE2L2",
    "KEAP1",
    "SLFN11",
    "MGMT",
    "BCL2",
    "BCL2L1",
    "MCL1",
    "CDK4",
    "MDM2",
    "RB1",
    "TP53",
    "ZEB1",
    "ZEB2",
    "TYMS",
    "TOP1",
    "TOP2A",
    "PARP1",
    "TXNRD1",
    "PSTK",
    "SEPSECS",
)

RESISTANCE_CRISPR_SPOTLIGHT_GENES: tuple[str, ...] = tuple(
    dict.fromkeys(
        list(RESISTANCE_EXPRESSION_MARKERS)
        + [
            "CDK6",
            "CDKN2A",
            "MDM4",
            "BRCA1",
            "BRCA2",
            "RAD51",
            "PARP2",
            "ATR",
            "CHEK1",
            "WEE1",
            "TDP1",
            "TDP2",
            "XRCC1",
            "FEN1",
            "GCLC",
            "GCLM",
            "GSS",
            "GSR",
            "SEPHS2",
            "EEFSEC",
            "SECISBP2",
            "NFS1",
            "FXN",
            "GLRX3",
            "HMGCR",
            "DHODH",
            "GCH1",
            "LPCAT3",
            "TFRC",
            "EMC2",
            "MMGT1",
            "ABCC1",
            "ABCC2",
            "TOP2B",
            "DHFR",
        ]
    )
)

# (alteration_name, gene_symbol) -> expected direction of mean_diff = alt - wt
POSITIVE_CONTROL_EXPECTATIONS: dict[tuple[str, str], str] = {
    ("MDM2_amp", "MDM2"): "negative",
    ("MDM2_amp", "CDK4"): "negative",
    ("RB1_loss", "CDK4"): "positive",
    ("RB1_loss", "CDK6"): "positive",
}

SIGN_CONVENTION_NOTE = (
    "Drug sensitivity sign convention: higher PRISM LFC or CTRP v2/GDSC2 AUC indicates "
    "greater drug resistance; lower CRISPR Chronos gene effect indicates greater gene "
    "dependency. Therefore, Spearman rho < 0 in resistance_crispr_combinations.csv means "
    "collateral sensitivity / candidate combination target in drug-resistant sarcoma lines "
    "(and subtype_adj_beta < 0 has the same direction). In resistance_expression_markers.csv, "
    "Spearman rho > 0 means higher mRNA expression associates with drug resistance, while "
    "rho < 0 means higher expression associates with drug sensitivity. In "
    "sl_genetic_dependencies.csv, mean_diff = mean(alt) - mean(wt); negative mean_diff "
    "indicates greater dependency (synthetic lethality) in genetically altered lines."
)

SL_OUT_COLS: list[str] = [
    "alteration",
    "biomarker_gene",
    "biomarker_mode",
    "gene",
    "n_alt",
    "n_wt",
    "mean_alt",
    "mean_wt",
    "mean_diff",
    "ci95_low",
    "ci95_high",
    "welch_p",
    "mwu_p",
    "bh_fdr_genome_wide",
    "adj_n",
    "adj_n_alt",
    "adj_n_wt",
    "adj_n_subtypes",
    "adj_n_singletons_dropped",
    "adj_beta",
    "adj_se",
    "adj_p",
    "bh_fdr_adj",
    "max_leverage",
    "small_sample_hc3_warning",
    "is_common_essential",
    "is_positive_control",
    "positive_control_expected_dir",
    "tcga_sarc_median_log2_rsem",
    "selection_reason",
    "fdr_scope",
]

RES_CRISPR_OUT_COLS: list[str] = [
    "screen",
    "drug_name",
    "drug_metric",
    "gene",
    "n",
    "spearman_rho",
    "ci95_low",
    "ci95_high",
    "spearman_p",
    "bh_fdr_genome_wide",
    "subtype_adj_n",
    "subtype_adj_n_subtypes",
    "subtype_adj_n_singletons_dropped",
    "subtype_adj_beta",
    "subtype_adj_se",
    "subtype_adj_p",
    "bh_fdr_subtype_adj",
    "max_leverage",
    "small_sample_hc3_warning",
    "is_common_essential",
    "is_spotlight_gene",
    "selection_reason",
    "interpretation",
    "fdr_scope",
]

RES_EXPR_OUT_COLS: list[str] = [
    "screen",
    "drug_name",
    "drug_metric",
    "marker_gene",
    "n",
    "spearman_rho",
    "ci95_low",
    "ci95_high",
    "spearman_p",
    "bh_fdr_panel",
    "subtype_adj_n",
    "subtype_adj_n_subtypes",
    "subtype_adj_n_singletons_dropped",
    "subtype_adj_beta",
    "subtype_adj_se",
    "subtype_adj_p",
    "bh_fdr_subtype_adj",
    "max_leverage",
    "small_sample_hc3_warning",
    "interpretation",
    "fdr_scope",
]

_Z_975 = 1.959963984540054


def _bh_adjust(p_values: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(arr)
    if np.any(finite):
        clipped = np.clip(arr[finite], 0.0, 1.0)
        _, qvals, _, _ = multipletests(clipped, method="fdr_bh")
        out[finite] = np.clip(qvals, 0.0, 1.0)
    return out


def _sanitize_df_no_inf(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        vals = out[num_cols].to_numpy(dtype=np.float64, copy=True)
        vals[~np.isfinite(vals)] = np.nan
        out[num_cols] = vals
    return out


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if np.isfinite(fv) else None
    if obj is None or isinstance(obj, str):
        return obj
    if pd.isna(obj):
        return None
    return str(obj)


def _build_fdr_scope_note(n_alt_eval: int, n_drugs_eval: int) -> str:
    return (
        "BH-FDR correction is applied strictly per alteration (across genome-wide tested "
        f"genes within each of the {n_alt_eval} evaluated alterations) for genetic SL, "
        f"per (screen, drug) across genome-wide tested genes within each of the {n_drugs_eval} "
        "evaluated focal drugs for resistance CRISPR combinations, and per (screen, drug) "
        "across the curated marker panel for resistance expression markers. "
        "Multiple-testing correction is NOT performed cross-panel across alterations or drugs."
    )


def _compute_max_leverage(x_treat: np.ndarray, Z_cov: np.ndarray) -> float:
    """Compute max diagonal of hat matrix H = X (X^T X)^{-1} X^T matching fit_ols_hc3_batch."""
    x_vec = np.asarray(x_treat, dtype=np.float64).reshape(-1)
    n = len(x_vec)
    if n < 4:
        return np.nan
    Z_arr = np.asarray(Z_cov, dtype=np.float64)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr[:, None]
    Z_red = _reduce_full_rank(Z_arr)
    if Z_red.shape[1] == 0:
        Z_red = np.ones((n, 1), dtype=np.float64)
    coef_x, _, _, _ = np.linalg.lstsq(Z_red, x_vec, rcond=None)
    x_res = x_vec - Z_red @ coef_x
    if float(np.dot(x_res, x_res)) <= 1e-10:
        return np.nan
    X = np.column_stack([x_vec, Z_red])
    if n - X.shape[1] <= 1:
        return np.nan
    Q, _ = np.linalg.qr(X, mode="reduced")
    h = np.sum(Q * Q, axis=1)
    max_h = float(np.max(h))
    return max_h if np.isfinite(max_h) else np.nan


def _get_sl_params(config: PipelineConfig) -> dict[str, Any]:
    sub = getattr(config.statistics, "sl_resistance", None)
    b_cfg = config.statistics.biomarkers
    return {
        "enabled": bool(getattr(sub, "enabled", True)) if sub is not None else True,
        "min_group_size": int(getattr(sub, "min_group_size", b_cfg.min_group_size)),
        "min_corr_samples": int(getattr(sub, "min_corr_samples", b_cfg.min_corr_samples)),
        "fdr_threshold": float(config.statistics.fdr_threshold),
        "focal_prism_drugs": [
            str(d).strip().upper()
            for d in getattr(sub, "focal_prism_drugs", list(DEFAULT_FOCAL_PRISM_DRUGS))
            if str(d).strip()
        ],
        "focal_ctrp_drugs": [
            str(d).strip().upper()
            for d in getattr(sub, "focal_ctrp_drugs", list(DEFAULT_FOCAL_CTRP_DRUGS))
            if str(d).strip()
        ],
        "focal_gdsc_drugs": [
            str(d).strip().upper()
            for d in getattr(sub, "focal_gdsc_drugs", list(DEFAULT_FOCAL_GDSC_DRUGS))
            if str(d).strip()
        ],
        "top_hits_per_pair": int(getattr(sub, "top_hits_per_pair", 25)),
    }


def _fisher_ci95_vec(rho: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rho_arr = np.asarray(rho, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    lo = np.full(rho_arr.shape, np.nan, dtype=np.float64)
    hi = np.full(rho_arr.shape, np.nan, dtype=np.float64)

    valid = np.isfinite(rho_arr) & np.isfinite(n_arr) & (n_arr > 3)
    if not np.any(valid):
        return lo, hi

    r_v = rho_arr[valid]
    n_v = n_arr[valid]
    r_clip = np.clip(r_v, -0.999999, 0.999999)
    z = np.arctanh(r_clip)
    se = 1.0 / np.sqrt(n_v - 3.0)
    lo_v = np.tanh(z - _Z_975 * se)
    hi_v = np.tanh(z + _Z_975 * se)

    # Exact +/-1 correlations have degenerate CI at the boundary.
    pos_one = r_v >= 1.0 - 1e-12
    neg_one = r_v <= -1.0 + 1e-12
    lo_v = np.where(pos_one, 1.0, np.where(neg_one, -1.0, lo_v))
    hi_v = np.where(pos_one, 1.0, np.where(neg_one, -1.0, hi_v))
    lo[valid] = np.clip(lo_v, -1.0, 1.0)
    hi[valid] = np.clip(hi_v, -1.0, 1.0)
    return lo, hi


def _build_subtype_design(
    subtypes: np.ndarray,
    *,
    prolif: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Keep only non-singleton subtypes (count >= 2) and build design matrix Z.

    Returns (keep_mask, Z_cov, n_subtypes_kept, n_singletons_dropped).
    """
    sub_clean = np.array(
        [
            str(s).strip() if s is not None and pd.notna(s) and str(s).strip() else "Unknown"
            for s in subtypes
        ],
        dtype=object,
    )
    finite_p = np.isfinite(prolif) if prolif is not None else np.ones(len(sub_clean), dtype=bool)
    eligible_idx = np.flatnonzero(finite_p)
    if eligible_idx.size == 0:
        return np.zeros(len(sub_clean), dtype=bool), np.empty((0, 0), dtype=np.float64), 0, 0

    vals, counts = np.unique(sub_clean[eligible_idx], return_counts=True)
    kept_levels = sorted(vals[counts >= 2].tolist())
    singletons_dropped = int(np.sum(counts < 2))
    if not kept_levels:
        return np.zeros(len(sub_clean), dtype=bool), np.empty((0, 0), dtype=np.float64), 0, singletons_dropped

    kept_set = set(kept_levels)
    keep_mask = finite_p & np.array([s in kept_set for s in sub_clean], dtype=bool)
    sub_kept = sub_clean[keep_mask]
    n_kept = len(sub_kept)

    cols: list[np.ndarray] = [np.ones(n_kept, dtype=np.float64)]
    if len(kept_levels) >= 2:
        # Use most frequent subtype as reference level for numerical stability.
        lvl_counts = {lvl: int(np.sum(sub_kept == lvl)) for lvl in kept_levels}
        ref = max(kept_levels, key=lambda l: (lvl_counts[l], l))
        for lvl in kept_levels:
            if lvl == ref:
                continue
            cols.append((sub_kept == lvl).astype(np.float64))
    if prolif is not None:
        cols.append(np.asarray(prolif[keep_mask], dtype=np.float64))
    return keep_mask, np.column_stack(cols), len(kept_levels), singletons_dropped


def _load_crispr_symbol_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, low_memory=False)
    df.index = df.index.astype(str).str.strip()
    df.index.name = "ModelID"

    rename_map: dict[str, str] = {}
    keep_cols: list[str] = []
    seen: set[str] = set()
    for col in df.columns:
        sym, _ = parse_gene_column(str(col))
        sym = sym.strip().upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        keep_cols.append(col)
        rename_map[col] = sym

    out = df[keep_cols].rename(columns=rename_map).apply(pd.to_numeric, errors="coerce")
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="first")]
    return out


def _load_tcga_sarc_median_expr(path: Path | None) -> tuple[dict[str, float], dict[str, Any]]:
    meta: dict[str, Any] = {
        "present": False,
        "transform": "log2(clip(RSEM, 0) + 1)",
        "n_genes": 0,
        "n_samples": 0,
        "note": "",
    }
    if path is None or not path.exists() or path.stat().st_size == 0:
        meta["note"] = "TCGA-SARC tarball missing; tcga_sarc_median_log2_rsem left empty."
        return {}, meta

    try:
        with tarfile.open(path, "r:*") as tf:
            target_member = None
            for m in tf.getmembers():
                if m.isfile() and Path(m.name).name.lower() == "data_mrna_seq_v2_rsem.txt":
                    target_member = m
                    break
            if target_member is None:
                meta["note"] = "data_mrna_seq_v2_rsem.txt not found inside tarball."
                return {}, meta
            extracted = tf.extractfile(target_member)
            if extracted is None:
                meta["note"] = "Could not extract data_mrna_seq_v2_rsem.txt."
                return {}, meta
            raw = pd.read_csv(extracted, sep="\t", comment="#", low_memory=False)
    except Exception as exc:  # pragma: no cover - defensive IO fallback
        meta["note"] = f"Failed reading TCGA-SARC tarball: {exc}"
        return {}, meta

    cols_upper = {str(c).strip().upper(): c for c in raw.columns}
    hugo_col = cols_upper.get("HUGO_SYMBOL")
    if hugo_col is None:
        meta["note"] = "Hugo_Symbol column missing in data_mrna_seq_v2_rsem.txt."
        return {}, meta

    drop_cols = {hugo_col}
    for opt in ("ENTREZ_GENE_ID", "DESCRIPTION"):
        if opt in cols_upper:
            drop_cols.add(cols_upper[opt])
    sample_cols = [c for c in raw.columns if c not in drop_cols]
    if not sample_cols:
        meta["note"] = "No expression sample columns found."
        return {}, meta

    syms = raw[hugo_col].fillna("").astype(str).str.strip().str.upper()
    valid = (syms != "") & (~syms.isin({"NAN", "NONE"}))
    num = raw.loc[valid, sample_cols].apply(pd.to_numeric, errors="coerce")
    num.index = syms.loc[valid].values
    num = num.groupby(level=0).median()
    vals = num.to_numpy(dtype=np.float64)
    vals = np.where(np.isfinite(vals), np.log2(np.clip(vals, 0.0, None) + 1.0), np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        meds = np.nanmedian(vals, axis=1)

    expr_map = {
        str(gene): float(m)
        for gene, m in zip(num.index.tolist(), meds.tolist())
        if np.isfinite(m)
    }
    meta.update(
        {
            "present": True,
            "n_genes": int(len(expr_map)),
            "n_samples": int(len(sample_cols)),
            "note": (
                f"Loaded {len(expr_map)} genes across {len(sample_cols)} TCGA-SARC samples "
                "(curated subset bundled in sarc_tcga_pan_can_atlas_2018.tar.gz)."
            ),
        }
    )
    return expr_map, meta


def _vectorized_mwu_two_sided(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute two-sided Mann-Whitney U p-values column-wise for NaN-free matrices."""
    m = a.shape[1]
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if a.shape[0] < 2 or b.shape[0] < 2:
        return np.full(m, np.nan, dtype=np.float64)
    try:
        res = stats.mannwhitneyu(a, b, axis=0, alternative="two-sided", method="asymptotic")
        p = np.asarray(res.pvalue, dtype=np.float64)
        # Constant identical columns yield NaN in scipy asymptotic tie variance
        both_const = (np.ptp(a, axis=0) <= 1e-12) & (np.ptp(b, axis=0) <= 1e-12)
        same_val = np.abs(a[0, :] - b[0, :]) <= 1e-12
        p = np.where(both_const & same_val, 1.0, p)
        return np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    except Exception:
        out = np.full(m, np.nan, dtype=np.float64)
        for j in range(m):
            aj = a[:, j]
            bj = b[:, j]
            if np.ptp(aj) <= 1e-12 and np.ptp(bj) <= 1e-12 and abs(aj[0] - bj[0]) <= 1e-12:
                out[j] = 1.0
                continue
            try:
                pv = float(stats.mannwhitneyu(aj, bj, alternative="two-sided").pvalue)
                out[j] = min(max(pv, 0.0), 1.0) if np.isfinite(pv) else 1.0
            except ValueError:
                out[j] = 1.0
        return out


def _vectorized_spearman_group(x: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast exact Spearman rho and two-sided t-approx p-value for NaN-free x and Y (n x m)."""
    n, m = Y.shape
    rho_out = np.full(m, np.nan, dtype=np.float64)
    p_out = np.full(m, np.nan, dtype=np.float64)
    if n < 4 or m == 0 or np.ptp(x) <= 1e-12:
        return rho_out, p_out

    rx = stats.rankdata(x, method="average")
    rx = rx - np.mean(rx)
    norm_x = float(np.sqrt(np.dot(rx, rx)))
    if not np.isfinite(norm_x) or norm_x <= 1e-12:
        return rho_out, p_out

    ry = stats.rankdata(Y, axis=0, method="average")
    ry -= np.mean(ry, axis=0, keepdims=True)
    norm_y = np.sqrt(np.sum(ry * ry, axis=0))
    valid = np.isfinite(norm_y) & (norm_y > 1e-12)
    if not np.any(valid):
        return rho_out, p_out

    num = rx @ ry[:, valid]
    r = np.clip(num / (norm_x * norm_y[valid]), -1.0, 1.0)
    rho_out[valid] = r

    denom = np.maximum(1.0 - r * r, 0.0)
    p_v = np.zeros_like(r)
    interior = denom > 1e-24
    if np.any(interior):
        t_stat = r[interior] * np.sqrt((n - 2.0) / denom[interior])
        p_v[interior] = 2.0 * stats.t.sf(np.abs(t_stat), df=n - 2)
    p_out[valid] = np.clip(np.where(np.isfinite(p_v), p_v, 1.0), 0.0, 1.0)
    return rho_out, p_out


def _compute_coamplification_overlap(
    alt_model_sets: dict[str, set[str]],
    alt_a: str = "MDM2_amp",
    alt_b: str = "CDK4_amp",
) -> dict[str, Any]:
    set_a = alt_model_sets.get(alt_a, set())
    set_b = alt_model_sets.get(alt_b, set())
    shared = sorted(set_a & set_b)
    union = set_a | set_b
    jaccard = float(len(shared) / len(union)) if union else None
    return {
        f"{alt_a}_vs_{alt_b}": {
            "alt_a": alt_a,
            "alt_b": alt_b,
            "n_mdm2": int(len(set_a)),
            "n_cdk4": int(len(set_b)),
            "n_shared": int(len(shared)),
            "n_union": int(len(union)),
            "jaccard": jaccard,
            "shared_model_ids": shared,
        }
    }


def analyze_genetic_synthetic_lethality(
    crispr_df: pd.DataFrame,
    sarc_ids: list[str],
    subtype_map: dict[str, str],
    prolif_series: pd.Series | None,
    *,
    mut_damaging_df: pd.DataFrame | None,
    mut_hotspot_df: pd.DataFrame | None,
    cn_df: pd.DataFrame | None,
    common_essentials: set[str],
    tcga_median_map: dict[str, float],
    config: PipelineConfig,
    min_group_size: int,
    top_hits_per_pair: int,
    export_results: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run genome-wide CRISPR synthetic lethality stratified by genetic alterations.

    Returns (exported_df, alt_audit, pos_ctrl_results, coamp_summary).
    """
    if crispr_df.empty or not sarc_ids:
        return pd.DataFrame(columns=SL_OUT_COLS), {}, {}, {}

    s_ids = [m for m in sarc_ids if m in crispr_df.index]
    if not s_ids:
        return pd.DataFrame(columns=SL_OUT_COLS), {}, {}, {}

    genes = np.asarray(crispr_df.columns.astype(str))
    m_genes = len(genes)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    is_ce_arr = np.array([g in common_essentials for g in genes], dtype=bool)
    tcga_arr = np.array([tcga_median_map.get(g, np.nan) for g in genes], dtype=np.float64)
    has_prolif = (
        prolif_series is not None
        and not prolif_series.empty
        and int(np.sum(np.isfinite(prolif_series.reindex(s_ids).to_numpy(dtype=np.float64)))) >= 4
    )

    fdr_thresh = float(config.statistics.fdr_threshold)
    selected_frames: list[pd.DataFrame] = []
    alt_audit: dict[str, Any] = {}
    pos_ctrl_results: dict[str, Any] = {}
    alt_model_sets: dict[str, set[str]] = {}

    for spec in config.statistics.biomarkers.genetic_biomarkers:
        status = build_genetic_biomarker_status(
            spec,
            s_ids,
            mut_damaging_df=mut_damaging_df,
            mut_hotspot_df=mut_hotspot_df,
            cn_df=cn_df,
            config=config,
        )
        alt_ids = [m for m in s_ids if status.get(m) is True]
        wt_ids = [m for m in s_ids if status.get(m) is False]
        alt_model_sets[spec.name] = set(alt_ids)
        uncalled = len(s_ids) - len(alt_ids) - len(wt_ids)

        entry: dict[str, Any] = {
            "gene": spec.gene,
            "mode": spec.mode,
            "fdr_threshold": fdr_thresh,
            "n_alt": int(len(alt_ids)),
            "n_wt": int(len(wt_ids)),
            "n_uncalled": int(uncalled),
            "tested": False,
            "skip_reason": None,
            "n_genes_tested": 0,
            "n_gw_fdr_sig": 0,
            "n_gw_fdr_sig_non_ce": 0,
            "n_adj_fdr_sig": 0,
            "n_adj_fdr_sig_non_ce": 0,
            "n_rows_exported": 0,
            "n_missing_gw_sig": 0,
            "n_missing_adj_sig": 0,
            "max_leverage": None,
            "small_sample_hc3_warning": bool(len(alt_ids) < SMALL_SAMPLE_ALT_THRESHOLD),
            "adj_model_covariates": (
                "subtype_fixed_effects + proliferation_score (HC3 OLS, singletons dropped)"
                if has_prolif
                else "subtype_fixed_effects (HC3 OLS, singletons dropped)"
            ),
        }

        if len(alt_ids) < min_group_size or len(wt_ids) < min_group_size:
            reason = (
                f"n_alt={len(alt_ids)} < min_group_size={min_group_size}"
                if len(alt_ids) < min_group_size
                else f"n_wt={len(wt_ids)} < min_group_size={min_group_size}"
            )
            entry["skip_reason"] = reason
            logger.info("SL [%s]: skipped (%s)", spec.name, reason)
            alt_audit[spec.name] = entry
            continue

        ordered_ids = alt_ids + wt_ids
        x_full = np.array([1.0] * len(alt_ids) + [0.0] * len(wt_ids), dtype=np.float64)
        sub_full = np.array([subtype_map.get(m, "Unknown") for m in ordered_ids], dtype=object)
        prolif_full = (
            prolif_series.reindex(ordered_ids).to_numpy(dtype=np.float64)
            if has_prolif and prolif_series is not None
            else None
        )
        Y_full = crispr_df.loc[ordered_ids].to_numpy(dtype=np.float64, copy=False)
        n_alt_full = len(alt_ids)

        Y_alt = Y_full[:n_alt_full, :]
        Y_wt = Y_full[n_alt_full:, :]
        n_alt_g = np.sum(np.isfinite(Y_alt), axis=0)
        n_wt_g = np.sum(np.isfinite(Y_wt), axis=0)
        valid_g = (n_alt_g >= min_group_size) & (n_wt_g >= min_group_size)

        if not np.any(valid_g):
            entry["skip_reason"] = "no_genes_meeting_min_group_size"
            alt_audit[spec.name] = entry
            continue

        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_alt = np.nanmean(Y_alt, axis=0)
            mean_wt = np.nanmean(Y_wt, axis=0)
            var_alt = np.nanvar(Y_alt, axis=0, ddof=1)
            var_wt = np.nanvar(Y_wt, axis=0, ddof=1)

        mean_diff = mean_alt - mean_wt
        se2 = (var_alt / np.maximum(n_alt_g, 1)) + (var_wt / np.maximum(n_wt_g, 1))
        se = np.sqrt(np.maximum(se2, 0.0))

        denom = (
            ((var_alt / np.maximum(n_alt_g, 1)) ** 2) / np.maximum(n_alt_g - 1, 1)
            + ((var_wt / np.maximum(n_wt_g, 1)) ** 2) / np.maximum(n_wt_g - 1, 1)
        )
        df_w = np.where(denom > 0.0, (se2**2) / np.maximum(denom, 1e-300), n_alt_g + n_wt_g - 2.0)

        welch_p = np.full(m_genes, np.nan, dtype=np.float64)
        ci_lo = np.full(m_genes, np.nan, dtype=np.float64)
        ci_hi = np.full(m_genes, np.nan, dtype=np.float64)

        pos_se = valid_g & np.isfinite(se) & (se > 1e-15) & np.isfinite(df_w) & (df_w > 0.0)
        if np.any(pos_se):
            t_stat = mean_diff[pos_se] / se[pos_se]
            welch_p[pos_se] = np.clip(2.0 * stats.t.sf(np.abs(t_stat), df_w[pos_se]), 0.0, 1.0)
            t_crit = stats.t.ppf(0.975, df_w[pos_se])
            ci_lo[pos_se] = mean_diff[pos_se] - t_crit * se[pos_se]
            ci_hi[pos_se] = mean_diff[pos_se] + t_crit * se[pos_se]

        zero_se = valid_g & np.isfinite(mean_diff) & (~pos_se)
        if np.any(zero_se):
            welch_p[zero_se] = np.where(np.isclose(mean_diff[zero_se], 0.0, atol=1e-12), 1.0, 0.0)
            ci_lo[zero_se] = mean_diff[zero_se]
            ci_hi[zero_se] = mean_diff[zero_se]

        # Group columns by identical finite-row mask for fast MWU + HC3 OLS
        mwu_p = np.full(m_genes, np.nan, dtype=np.float64)
        adj_n = np.zeros(m_genes, dtype=int)
        adj_n_alt = np.zeros(m_genes, dtype=int)
        adj_n_wt = np.zeros(m_genes, dtype=int)
        adj_n_sub = np.zeros(m_genes, dtype=int)
        adj_n_drop = np.zeros(m_genes, dtype=int)
        adj_beta = np.full(m_genes, np.nan, dtype=np.float64)
        adj_se = np.full(m_genes, np.nan, dtype=np.float64)
        adj_p = np.full(m_genes, np.nan, dtype=np.float64)
        max_lev = np.full(m_genes, np.nan, dtype=np.float64)
        hc3_warn = np.zeros(m_genes, dtype=bool)

        fin_mat = np.isfinite(Y_full)
        mask_groups: dict[bytes, list[int]] = {}
        for j in np.flatnonzero(valid_g):
            key = fin_mat[:, j].tobytes()
            mask_groups.setdefault(key, []).append(int(j))

        for mask_bytes, col_list in mask_groups.items():
            row_mask = np.frombuffer(mask_bytes, dtype=bool)
            idx_arr = np.asarray(col_list, dtype=int)
            x_grp = x_full[row_mask]
            alt_r = x_grp == 1.0
            wt_r = x_grp == 0.0

            Y_grp = Y_full[np.ix_(row_mask, idx_arr)]
            mwu_p[idx_arr] = _vectorized_mwu_two_sided(Y_grp[alt_r, :], Y_grp[wt_r, :])

            # Subtype + proliferation-adjusted HC3 OLS (drop singleton subtypes)
            sub_grp = sub_full[row_mask]
            p_grp = prolif_full[row_mask] if prolif_full is not None else None
            keep_sub, Z_cov, n_sub_kept, n_sing_drop = _build_subtype_design(
                sub_grp, prolif=p_grp
            )
            adj_n_sub[idx_arr] = n_sub_kept
            adj_n_drop[idx_arr] = n_sing_drop
            if n_sub_kept == 0:
                hc3_warn[idx_arr] = n_alt_g[idx_arr] < SMALL_SAMPLE_ALT_THRESHOLD
                continue
            x_adj = x_grp[keep_sub]
            n_a_adj = int(np.sum(x_adj == 1.0))
            n_w_adj = int(np.sum(x_adj == 0.0))
            adj_n[idx_arr] = int(len(x_adj))
            adj_n_alt[idx_arr] = n_a_adj
            adj_n_wt[idx_arr] = n_w_adj
            if n_a_adj < min_group_size or n_w_adj < min_group_size:
                hc3_warn[idx_arr] = True
                continue
            ml = _compute_max_leverage(x_adj, Z_cov)
            max_lev[idx_arr] = ml
            is_warn = bool(
                n_a_adj < SMALL_SAMPLE_ALT_THRESHOLD
                or (np.isfinite(ml) and ml > HIGH_LEVERAGE_THRESHOLD)
            )
            hc3_warn[idx_arr] = is_warn
            b_arr, s_arr, p_arr = fit_ols_hc3_batch(Y_grp[keep_sub, :], x_adj, Z_cov)
            adj_beta[idx_arr] = b_arr
            adj_se[idx_arr] = s_arr
            adj_p[idx_arr] = p_arr

        bh_gw = _bh_adjust(welch_p)
        bh_adj = _bh_adjust(adj_p)

        # Honest split positive-control verification on FULL genome-wide stats
        for (pc_alt, pc_gene), exp_dir in POSITIVE_CONTROL_EXPECTATIONS.items():
            if pc_alt != spec.name:
                continue
            j = gene_to_idx.get(pc_gene)
            key = f"{pc_alt}->{pc_gene}"
            if j is None or not valid_g[j]:
                pos_ctrl_results[key] = {
                    "alteration": pc_alt,
                    "gene": pc_gene,
                    "expected_direction": exp_dir,
                    "present": False,
                    "direction_concordant_unadj": None,
                    "unadj_p_lt_005": None,
                    "direction_concordant_adj": None,
                    "adj_p_lt_005": None,
                }
                continue
            md = float(mean_diff[j])
            wp = float(welch_p[j]) if np.isfinite(welch_p[j]) else None
            ab = float(adj_beta[j]) if np.isfinite(adj_beta[j]) else None
            ap = float(adj_p[j]) if np.isfinite(adj_p[j]) else None
            dir_unadj = bool(
                np.isfinite(md) and ((md < 0.0) if exp_dir == "negative" else (md > 0.0))
            )
            dir_adj = (
                bool((ab < 0.0) if exp_dir == "negative" else (ab > 0.0))
                if ab is not None
                else None
            )
            pos_ctrl_results[key] = {
                "alteration": pc_alt,
                "gene": pc_gene,
                "expected_direction": exp_dir,
                "present": True,
                "n_alt": int(n_alt_g[j]),
                "n_wt": int(n_wt_g[j]),
                "mean_alt": float(mean_alt[j]) if np.isfinite(mean_alt[j]) else None,
                "mean_wt": float(mean_wt[j]) if np.isfinite(mean_wt[j]) else None,
                "mean_diff": md if np.isfinite(md) else None,
                "ci95_low": float(ci_lo[j]) if np.isfinite(ci_lo[j]) else None,
                "ci95_high": float(ci_hi[j]) if np.isfinite(ci_hi[j]) else None,
                "unadj_p": wp,
                "welch_p": wp,
                "mwu_p": float(mwu_p[j]) if np.isfinite(mwu_p[j]) else None,
                "bh_fdr_genome_wide": float(bh_gw[j]) if np.isfinite(bh_gw[j]) else None,
                "direction_concordant_unadj": dir_unadj,
                "unadj_p_lt_005": bool(wp < 0.05) if wp is not None else None,
                "adj_n": int(adj_n[j]),
                "adj_n_alt": int(adj_n_alt[j]),
                "adj_n_wt": int(adj_n_wt[j]),
                "adj_beta": ab,
                "adj_se": float(adj_se[j]) if np.isfinite(adj_se[j]) else None,
                "adj_p": ap,
                "bh_fdr_adj": float(bh_adj[j]) if np.isfinite(bh_adj[j]) else None,
                "direction_concordant_adj": dir_adj,
                "adj_p_lt_005": bool(ap < 0.05) if ap is not None else None,
                "max_leverage": float(max_lev[j]) if np.isfinite(max_lev[j]) else None,
                "small_sample_hc3_warning": bool(hc3_warn[j]),
            }

        tested_idx = np.flatnonzero(valid_g)
        df_full = pd.DataFrame(
            {
                "alteration": spec.name,
                "biomarker_gene": spec.gene.strip().upper(),
                "biomarker_mode": spec.mode,
                "gene": genes[tested_idx],
                "n_alt": n_alt_g[tested_idx].astype(int),
                "n_wt": n_wt_g[tested_idx].astype(int),
                "mean_alt": mean_alt[tested_idx],
                "mean_wt": mean_wt[tested_idx],
                "mean_diff": mean_diff[tested_idx],
                "ci95_low": ci_lo[tested_idx],
                "ci95_high": ci_hi[tested_idx],
                "welch_p": welch_p[tested_idx],
                "mwu_p": mwu_p[tested_idx],
                "bh_fdr_genome_wide": bh_gw[tested_idx],
                "adj_n": adj_n[tested_idx],
                "adj_n_alt": adj_n_alt[tested_idx],
                "adj_n_wt": adj_n_wt[tested_idx],
                "adj_n_subtypes": adj_n_sub[tested_idx],
                "adj_n_singletons_dropped": adj_n_drop[tested_idx],
                "adj_beta": adj_beta[tested_idx],
                "adj_se": adj_se[tested_idx],
                "adj_p": adj_p[tested_idx],
                "bh_fdr_adj": bh_adj[tested_idx],
                "max_leverage": max_lev[tested_idx],
                "small_sample_hc3_warning": hc3_warn[tested_idx],
                "is_common_essential": is_ce_arr[tested_idx],
                "is_positive_control": [
                    (spec.name, g) in POSITIVE_CONTROL_EXPECTATIONS for g in genes[tested_idx]
                ],
                "positive_control_expected_dir": [
                    POSITIVE_CONTROL_EXPECTATIONS.get((spec.name, g), "")
                    for g in genes[tested_idx]
                ],
                "tcga_sarc_median_log2_rsem": tcga_arr[tested_idx],
                "fdr_scope": (
                    f"per_alteration_genome_wide:{spec.name} "
                    f"(n_genes={len(tested_idx)}; not cross-alteration)"
                ),
            }
        )

        fdr_gw_sig = (df_full["bh_fdr_genome_wide"] < fdr_thresh).fillna(False)
        fdr_adj_sig = (df_full["bh_fdr_adj"] < fdr_thresh).fillna(False)
        non_ce = ~df_full["is_common_essential"]
        fin_lev = df_full["max_leverage"].dropna()
        max_lev_summary = float(fin_lev.max()) if not fin_lev.empty else None
        warn_summary = bool(df_full["small_sample_hc3_warning"].any())

        if export_results:
            # P1-1: Export ALL gw_fdr and adj_fdr significant hits + top N unadj neg/pos + PCs
            reasons: dict[int, list[str]] = {}

            def _tag(indices: Sequence[int], label: str) -> None:
                for idx in indices:
                    ii = int(idx)
                    lst = reasons.setdefault(ii, [])
                    if label not in lst:
                        lst.append(label)

            _tag(df_full.index[fdr_gw_sig].tolist(), "gw_fdr")
            _tag(df_full.index[fdr_adj_sig].tolist(), "adj_fdr")

            neg_sub = df_full[df_full["mean_diff"] < 0.0].sort_values(
                by=["welch_p", "mean_diff", "gene"], ascending=[True, True, True], na_position="last"
            )
            _tag(neg_sub.head(top_hits_per_pair).index.tolist(), "top_unadj_neg")

            pos_sub = df_full[df_full["mean_diff"] > 0.0].sort_values(
                by=["welch_p", "mean_diff", "gene"], ascending=[True, False, True], na_position="last"
            )
            _tag(pos_sub.head(top_hits_per_pair).index.tolist(), "top_unadj_pos")

            _tag(df_full.index[df_full["is_positive_control"]].tolist(), "positive_control")

            keep_idx = sorted(reasons.keys())
            df_sel = df_full.loc[keep_idx].copy()
            df_sel["selection_reason"] = [";".join(reasons[int(i)]) for i in keep_idx]
            df_sel = df_sel.sort_values(
                by=["is_positive_control", "bh_fdr_adj", "bh_fdr_genome_wide", "welch_p", "mean_diff"],
                ascending=[False, True, True, True, True],
                na_position="last",
            ).reset_index(drop=True)
            selected_frames.append(df_sel)

            exported_genes = set(df_sel["gene"].tolist())
            gw_sig_genes = set(df_full.loc[fdr_gw_sig, "gene"].tolist())
            adj_sig_genes = set(df_full.loc[fdr_adj_sig, "gene"].tolist())
            n_missing_gw = len(gw_sig_genes - exported_genes)
            n_missing_adj = len(adj_sig_genes - exported_genes)
            n_exported = int(len(df_sel))
        else:
            n_exported = 0
            n_missing_gw = 0
            n_missing_adj = 0

        entry.update(
            {
                "tested": True,
                "n_genes_tested": int(len(df_full)),
                "n_gw_fdr_sig": int(fdr_gw_sig.sum()),
                "n_gw_fdr_sig_non_ce": int((fdr_gw_sig & non_ce).sum()),
                "n_adj_fdr_sig": int(fdr_adj_sig.sum()),
                "n_adj_fdr_sig_non_ce": int((fdr_adj_sig & non_ce).sum()),
                "n_rows_exported": n_exported,
                "n_missing_gw_sig": int(n_missing_gw),
                "n_missing_adj_sig": int(n_missing_adj),
                "max_leverage": max_lev_summary,
                "small_sample_hc3_warning": warn_summary,
            }
        )
        alt_audit[spec.name] = entry
        if export_results:
            logger.info(
                "SL [%s]: alt=%d wt=%d tested=%d gw_FDR<%.3g=%d (non-CE=%d) adj_FDR<%.3g=%d "
                "max_lev=%s warn=%s exported=%d (missing_gw=%d, missing_adj=%d)",
                spec.name,
                len(alt_ids),
                len(wt_ids),
                len(df_full),
                fdr_thresh,
                entry["n_gw_fdr_sig"],
                entry["n_gw_fdr_sig_non_ce"],
                fdr_thresh,
                entry["n_adj_fdr_sig"],
                f"{max_lev_summary:.3f}" if max_lev_summary is not None else "NA",
                warn_summary,
                n_exported,
                n_missing_gw,
                n_missing_adj,
            )

    coamp_summary = _compute_coamplification_overlap(alt_model_sets)
    out_df = (
        pd.concat(selected_frames, ignore_index=True)[SL_OUT_COLS]
        if selected_frames
        else pd.DataFrame(columns=SL_OUT_COLS)
    )
    return _sanitize_df_no_inf(out_df), alt_audit, pos_ctrl_results, coamp_summary


def _load_prism_focal_matrix(
    prism_matrix_path: Path,
    prism_meta_path: Path,
    focal_drugs: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta: dict[str, Any] = {"present": False, "matched_drugs": {}, "missing_drugs": list(focal_drugs)}
    if not prism_matrix_path.exists() or not prism_meta_path.exists():
        return pd.DataFrame(), meta

    pm = pd.read_csv(prism_meta_path, low_memory=False)
    if pm.empty or not {"compound_key", "drug_name"}.issubset(pm.columns):
        return pd.DataFrame(), meta

    pm["compound_key"] = pm["compound_key"].astype(str)
    pm["_name_upper"] = pm["drug_name"].fillna("").astype(str).str.strip().str.upper()
    pm["_name_norm"] = pm["drug_name"].map(_norm_alnum)

    matched_ck_by_drug: dict[str, list[str]] = {}
    all_cks: list[str] = []
    header_cols = set(pd.read_csv(prism_matrix_path, nrows=0).columns.tolist())

    for drug in focal_drugs:
        du = drug.strip().upper()
        dn = _norm_alnum(du)
        sub = pm[pm["_name_upper"] == du]
        if sub.empty and dn:
            sub = pm[pm["_name_norm"] == dn]
        cks = [ck for ck in sub["compound_key"].tolist() if ck in header_cols]
        if cks:
            matched_ck_by_drug[du] = cks
            all_cks.extend(cks)

    if not all_cks:
        return pd.DataFrame(), meta

    first_col = pd.read_csv(prism_matrix_path, nrows=0).columns.tolist()[0]
    use_cols = [first_col] + list(dict.fromkeys(all_cks))
    mat = pd.read_csv(prism_matrix_path, usecols=use_cols, index_col=0, low_memory=False)
    mat.index = mat.index.astype(str).str.strip()
    mat.index.name = "ModelID"
    if mat.index.has_duplicates:
        mat = mat[~mat.index.duplicated(keep="first")]

    out = pd.DataFrame(index=mat.index)
    for drug, cks in matched_ck_by_drug.items():
        sub_vals = mat[cks].apply(pd.to_numeric, errors="coerce")
        out[drug] = sub_vals.median(axis=1)

    meta.update(
        {
            "present": True,
            "matched_drugs": {k: len(v) for k, v in matched_ck_by_drug.items()},
            "missing_drugs": [d for d in focal_drugs if d.strip().upper() not in matched_ck_by_drug],
        }
    )
    return out, meta


def _load_external_focal_matrix(
    screen: str,
    path: Path | None,
    model_df: pd.DataFrame,
    focal_drugs: Sequence[str],
    config: PipelineConfig,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    meta: dict[str, Any] = {
        "present": False,
        "matched_drugs": [],
        "missing_drugs": list(focal_drugs),
        "n_sarc_cohort": 0,
    }
    if path is None or not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(), [], meta

    focal_canon = list(dict.fromkeys(_canonical_drug_name(d) for d in focal_drugs if d.strip()))
    if screen == "CTRPv2":
        raw_df, load_meta = load_ctrp_v2_table(path)
        mode = "ctrp"
    elif screen == "GDSC2":
        raw_df, load_meta = load_gdsc_table(path, "GDSC2")
        mode = "gdsc"
    else:
        return pd.DataFrame(), [], meta

    if raw_df.empty:
        return pd.DataFrame(), [], meta

    sub_df = raw_df[raw_df["drug_name"].isin(set(focal_canon))].copy()
    if sub_df.empty:
        meta["polarity_conversion"] = load_meta.get("polarity_conversion", "")
        return pd.DataFrame(), [], meta

    mapped = map_external_to_depmap(sub_df, model_df, mode=mode)
    auc_mat, _, _ = _aggregate_auc_matrix(mapped)
    if auc_mat.empty:
        return pd.DataFrame(), [], meta

    cohorts = classify_external_cohorts(auc_mat, model_df, config)
    sarc_ids = list(cohorts.get("pan_sarcoma", []))
    matched = [d for d in focal_canon if d in auc_mat.columns]
    meta.update(
        {
            "present": True,
            "polarity_conversion": load_meta.get("polarity_conversion", ""),
            "matched_drugs": matched,
            "missing_drugs": [d for d in focal_canon if d not in auc_mat.columns],
            "n_sarc_cohort": int(len(sarc_ids)),
        }
    )
    return auc_mat[matched].copy(), sarc_ids, meta


def _interpret_crispr_rho(rho: float) -> str:
    if not np.isfinite(rho):
        return "not_evaluable"
    if rho < 0.0:
        return "collateral_sensitivity_combo_target_in_resistant"
    if rho > 0.0:
        return "sensitivity_dependency_or_resistance_buffer"
    return "no_association"


def _interpret_expr_rho(rho: float) -> str:
    if not np.isfinite(rho):
        return "not_evaluable"
    if rho > 0.0:
        return "resistance_associated_marker"
    if rho < 0.0:
        return "sensitivity_associated_marker"
    return "no_association"


def analyze_resistance_crispr_and_expression(
    screen_tables: list[dict[str, Any]],
    crispr_df: pd.DataFrame,
    crispr_sarc_ids: list[str],
    expr_df: pd.DataFrame | None,
    subtype_map: dict[str, str],
    common_essentials: set[str],
    config: PipelineConfig,
    min_corr_samples: int,
    top_hits_per_pair: int,
    export_results: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Correlate focal drug resistance metrics with genome-wide CRISPR and curated mRNA."""
    crispr_chunks: list[pd.DataFrame] = []
    expr_chunks: list[pd.DataFrame] = []
    drug_audit: dict[str, Any] = {}
    spotlight_set = set(RESISTANCE_CRISPR_SPOTLIGHT_GENES)
    fdr_thresh = float(config.statistics.fdr_threshold)

    genes = np.asarray(crispr_df.columns.astype(str)) if not crispr_df.empty else np.empty(0, dtype=str)
    m_genes = len(genes)
    is_ce_arr = np.array([g in common_essentials for g in genes], dtype=bool)
    is_spot_arr = np.array([g in spotlight_set for g in genes], dtype=bool)
    crispr_sarc_set = set(crispr_sarc_ids)

    marker_genes = (
        [g for g in RESISTANCE_EXPRESSION_MARKERS if g in expr_df.columns]
        if expr_df is not None and not expr_df.empty
        else []
    )

    for tbl in screen_tables:
        screen = str(tbl["screen"])
        metric_label = str(tbl["metric"])
        mat: pd.DataFrame = tbl["matrix"]
        expr_sarc_ids: list[str] = tbl["sarc_ids"]
        if mat.empty:
            continue

        for drug in mat.columns.tolist():
            drug_key = f"{screen}:{drug}"
            d_series = pd.to_numeric(mat[drug], errors="coerce").dropna()
            d_entry: dict[str, Any] = {
                "screen": screen,
                "drug_name": drug,
                "drug_metric": metric_label,
                "fdr_threshold": fdr_thresh,
                "crispr_n_overlap": 0,
                "crispr_tested": False,
                "crispr_n_genes_tested": 0,
                "crispr_n_gw_fdr_sig": 0,
                "crispr_n_gw_fdr_sig_neg_non_ce": 0,
                "crispr_n_adj_fdr_sig": 0,
                "crispr_n_rows_exported": 0,
                "crispr_n_missing_gw_sig": 0,
                "crispr_n_missing_adj_sig": 0,
                "crispr_max_leverage": None,
                "crispr_small_sample_hc3_warning": False,
                "crispr_min_subtype_adj_fdr_among_gw_sig": None,
                "expr_n_overlap": 0,
                "expr_tested": False,
                "expr_n_markers_tested": 0,
                "expr_n_panel_fdr_sig": 0,
                "expr_n_adj_fdr_sig": 0,
                "expr_n_rows_exported": 0,
                "expr_n_missing_panel_sig": 0,
                "expr_n_missing_adj_sig": 0,
                "expr_max_leverage": None,
                "expr_min_subtype_adj_fdr": None,
            }

            # --- Part 2A: Genome-wide CRISPR collateral sensitivity ---
            if not crispr_df.empty:
                ov_c = [m for m in d_series.index.tolist() if m in crispr_sarc_set and m in crispr_df.index]
                d_entry["crispr_n_overlap"] = int(len(ov_c))
                if len(ov_c) >= min_corr_samples:
                    x_full = d_series.loc[ov_c].to_numpy(dtype=np.float64)
                    sub_full = np.array([subtype_map.get(m, "Unknown") for m in ov_c], dtype=object)
                    Y_full = crispr_df.loc[ov_c].to_numpy(dtype=np.float64, copy=False)

                    n_arr = np.zeros(m_genes, dtype=int)
                    rho_arr = np.full(m_genes, np.nan, dtype=np.float64)
                    p_arr = np.full(m_genes, np.nan, dtype=np.float64)
                    adj_n = np.zeros(m_genes, dtype=int)
                    adj_n_sub = np.zeros(m_genes, dtype=int)
                    adj_n_drop = np.zeros(m_genes, dtype=int)
                    adj_beta = np.full(m_genes, np.nan, dtype=np.float64)
                    adj_se = np.full(m_genes, np.nan, dtype=np.float64)
                    adj_p = np.full(m_genes, np.nan, dtype=np.float64)
                    max_lev = np.full(m_genes, np.nan, dtype=np.float64)
                    hc3_warn = np.zeros(m_genes, dtype=bool)

                    fin_mat = np.isfinite(Y_full)
                    n_fin_g = np.sum(fin_mat, axis=0)
                    mask_groups: dict[bytes, list[int]] = {}
                    for j in np.flatnonzero(n_fin_g >= min_corr_samples):
                        mask_groups.setdefault(fin_mat[:, j].tobytes(), []).append(int(j))

                    for mask_bytes, col_list in mask_groups.items():
                        row_mask = np.frombuffer(mask_bytes, dtype=bool)
                        idx_arr = np.asarray(col_list, dtype=int)
                        x_grp = x_full[row_mask]
                        Y_grp = Y_full[np.ix_(row_mask, idx_arr)]
                        n_arr[idx_arr] = int(len(x_grp))

                        r_grp, p_grp = _vectorized_spearman_group(x_grp, Y_grp)
                        rho_arr[idx_arr] = r_grp
                        p_arr[idx_arr] = p_grp

                        # Subtype-adjusted HC3 OLS (drop singleton subtypes)
                        keep_sub, Z_cov, n_sub_k, n_drop = _build_subtype_design(
                            sub_full[row_mask], prolif=None
                        )
                        adj_n_sub[idx_arr] = n_sub_k
                        adj_n_drop[idx_arr] = n_drop
                        if n_sub_k == 0 or int(np.sum(keep_sub)) < min_corr_samples:
                            hc3_warn[idx_arr] = int(np.sum(keep_sub)) < SMALL_SAMPLE_ALT_THRESHOLD
                            continue
                        x_adj = x_grp[keep_sub]
                        if np.ptp(x_adj) <= 1e-12:
                            continue
                        n_a = int(len(x_adj))
                        adj_n[idx_arr] = n_a
                        ml = _compute_max_leverage(x_adj, Z_cov)
                        max_lev[idx_arr] = ml
                        hc3_warn[idx_arr] = bool(
                            n_a < SMALL_SAMPLE_ALT_THRESHOLD
                            or (np.isfinite(ml) and ml > HIGH_LEVERAGE_THRESHOLD)
                        )
                        b_g, s_g, pa_g = fit_ols_hc3_batch(Y_grp[keep_sub, :], x_adj, Z_cov)
                        adj_beta[idx_arr] = b_g
                        adj_se[idx_arr] = s_g
                        adj_p[idx_arr] = pa_g

                    valid_g = np.isfinite(rho_arr)
                    if np.any(valid_g):
                        ci_lo, ci_hi = _fisher_ci95_vec(rho_arr, n_arr)
                        bh_gw = _bh_adjust(p_arr)
                        bh_adj = _bh_adjust(adj_p)

                        t_idx = np.flatnonzero(valid_g)
                        df_full = pd.DataFrame(
                            {
                                "screen": screen,
                                "drug_name": drug,
                                "drug_metric": metric_label,
                                "gene": genes[t_idx],
                                "n": n_arr[t_idx].astype(int),
                                "spearman_rho": rho_arr[t_idx],
                                "ci95_low": ci_lo[t_idx],
                                "ci95_high": ci_hi[t_idx],
                                "spearman_p": p_arr[t_idx],
                                "bh_fdr_genome_wide": bh_gw[t_idx],
                                "subtype_adj_n": adj_n[t_idx],
                                "subtype_adj_n_subtypes": adj_n_sub[t_idx],
                                "subtype_adj_n_singletons_dropped": adj_n_drop[t_idx],
                                "subtype_adj_beta": adj_beta[t_idx],
                                "subtype_adj_se": adj_se[t_idx],
                                "subtype_adj_p": adj_p[t_idx],
                                "bh_fdr_subtype_adj": bh_adj[t_idx],
                                "max_leverage": max_lev[t_idx],
                                "small_sample_hc3_warning": hc3_warn[t_idx],
                                "is_common_essential": is_ce_arr[t_idx],
                                "is_spotlight_gene": is_spot_arr[t_idx],
                                "interpretation": [
                                    _interpret_crispr_rho(float(v)) for v in rho_arr[t_idx]
                                ],
                                "fdr_scope": (
                                    f"per_drug_genome_wide:{screen}:{drug} "
                                    f"(n_genes={len(t_idx)}; not cross-drug)"
                                ),
                            }
                        )

                        fdr_sig = (df_full["bh_fdr_genome_wide"] < fdr_thresh).fillna(False)
                        adj_sig = (df_full["bh_fdr_subtype_adj"] < fdr_thresh).fillna(False)
                        fin_lev = df_full["max_leverage"].dropna()
                        max_lev_val = float(fin_lev.max()) if not fin_lev.empty else None
                        gw_adj_fdrs = df_full.loc[fdr_sig, "bh_fdr_subtype_adj"].dropna()
                        min_adj_among_gw = float(gw_adj_fdrs.min()) if not gw_adj_fdrs.empty else None

                        if export_results:
                            # P1-1: Export ALL gw_fdr and adj_fdr significant hits + top N unadj + spotlight
                            reasons: dict[int, list[str]] = {}

                            def _tag_c(indices: Sequence[int], label: str) -> None:
                                for idx in indices:
                                    ii = int(idx)
                                    lst = reasons.setdefault(ii, [])
                                    if label not in lst:
                                        lst.append(label)

                            _tag_c(df_full.index[fdr_sig].tolist(), "gw_fdr")
                            _tag_c(df_full.index[adj_sig].tolist(), "adj_fdr")

                            neg_s = df_full[df_full["spearman_rho"] < 0.0].sort_values(
                                by=["spearman_p", "spearman_rho", "gene"],
                                ascending=[True, True, True],
                                na_position="last",
                            )
                            _tag_c(neg_s.head(top_hits_per_pair).index.tolist(), "top_unadj_neg")

                            pos_s = df_full[df_full["spearman_rho"] > 0.0].sort_values(
                                by=["spearman_p", "spearman_rho", "gene"],
                                ascending=[True, False, True],
                                na_position="last",
                            )
                            _tag_c(pos_s.head(top_hits_per_pair).index.tolist(), "top_unadj_pos")

                            _tag_c(df_full.index[df_full["is_spotlight_gene"]].tolist(), "spotlight")

                            keep_idx = sorted(reasons.keys())
                            df_sel = df_full.loc[keep_idx].copy()
                            df_sel["selection_reason"] = [";".join(reasons[int(i)]) for i in keep_idx]
                            df_sel = df_sel.sort_values(
                                by=["bh_fdr_subtype_adj", "bh_fdr_genome_wide", "spearman_p", "spearman_rho"],
                                ascending=[True, True, True, True],
                                na_position="last",
                            ).reset_index(drop=True)
                            crispr_chunks.append(df_sel)

                            exported_g = set(df_sel["gene"].tolist())
                            gw_g = set(df_full.loc[fdr_sig, "gene"].tolist())
                            adj_g = set(df_full.loc[adj_sig, "gene"].tolist())
                            n_exported = int(len(df_sel))
                            n_miss_gw = len(gw_g - exported_g)
                            n_miss_adj = len(adj_g - exported_g)
                        else:
                            n_exported = 0
                            n_miss_gw = 0
                            n_miss_adj = 0

                        d_entry.update(
                            {
                                "crispr_tested": True,
                                "crispr_n_genes_tested": int(len(df_full)),
                                "crispr_n_gw_fdr_sig": int(fdr_sig.sum()),
                                "crispr_n_gw_fdr_sig_neg_non_ce": int(
                                    (
                                        fdr_sig
                                        & (df_full["spearman_rho"] < 0.0)
                                        & (~df_full["is_common_essential"])
                                    ).sum()
                                ),
                                "crispr_n_adj_fdr_sig": int(adj_sig.sum()),
                                "crispr_n_rows_exported": n_exported,
                                "crispr_n_missing_gw_sig": int(n_miss_gw),
                                "crispr_n_missing_adj_sig": int(n_miss_adj),
                                "crispr_max_leverage": max_lev_val,
                                "crispr_small_sample_hc3_warning": bool(
                                    df_full["small_sample_hc3_warning"].any()
                                ),
                                "crispr_min_subtype_adj_fdr_among_gw_sig": min_adj_among_gw,
                            }
                        )

            # --- Part 2B: Curated expression resistance markers ---
            if expr_df is not None and not expr_df.empty and marker_genes:
                expr_sarc_set = set(expr_sarc_ids)
                ov_e = [m for m in d_series.index.tolist() if m in expr_sarc_set and m in expr_df.index]
                d_entry["expr_n_overlap"] = int(len(ov_e))
                if len(ov_e) >= min_corr_samples:
                    x_e = d_series.loc[ov_e].to_numpy(dtype=np.float64)
                    sub_e = np.array([subtype_map.get(m, "Unknown") for m in ov_e], dtype=object)
                    e_rows: list[dict[str, Any]] = []
                    for g in marker_genes:
                        y_e = pd.to_numeric(expr_df.loc[ov_e, g], errors="coerce").to_numpy(dtype=np.float64)
                        mask = np.isfinite(x_e) & np.isfinite(y_e)
                        n_pair = int(np.sum(mask))
                        if n_pair < min_corr_samples:
                            continue
                        xv = x_e[mask]
                        yv = y_e[mask]
                        if np.ptp(xv) <= 1e-12 or np.ptp(yv) <= 1e-12:
                            continue
                        sp = stats.spearmanr(xv, yv)
                        rho = float(sp.statistic) if np.isfinite(sp.statistic) else np.nan
                        sp_p = float(sp.pvalue) if np.isfinite(sp.pvalue) else np.nan
                        if not np.isfinite(rho):
                            continue
                        lo_arr, hi_arr = _fisher_ci95_vec(np.array([rho]), np.array([n_pair]))

                        keep_sub, Z_cov, n_sub_k, n_drop = _build_subtype_design(
                            sub_e[mask], prolif=None
                        )
                        s_n = 0
                        sb = sse = sp_adj = ml = np.nan
                        warn_e = False
                        if n_sub_k > 0 and int(np.sum(keep_sub)) >= min_corr_samples and np.ptp(xv[keep_sub]) > 1e-12:
                            s_n = int(np.sum(keep_sub))
                            ml = _compute_max_leverage(xv[keep_sub], Z_cov)
                            warn_e = bool(
                                s_n < SMALL_SAMPLE_ALT_THRESHOLD
                                or (np.isfinite(ml) and ml > HIGH_LEVERAGE_THRESHOLD)
                            )
                            b_a, se_a, p_a = fit_ols_hc3_batch(
                                yv[keep_sub][:, None], xv[keep_sub], Z_cov
                            )
                            sb, sse, sp_adj = float(b_a[0]), float(se_a[0]), float(p_a[0])

                        e_rows.append(
                            {
                                "screen": screen,
                                "drug_name": drug,
                                "drug_metric": metric_label,
                                "marker_gene": g,
                                "n": n_pair,
                                "spearman_rho": rho,
                                "ci95_low": float(lo_arr[0]),
                                "ci95_high": float(hi_arr[0]),
                                "spearman_p": min(max(sp_p, 0.0), 1.0) if np.isfinite(sp_p) else 1.0,
                                "subtype_adj_n": s_n,
                                "subtype_adj_n_subtypes": n_sub_k,
                                "subtype_adj_n_singletons_dropped": n_drop,
                                "subtype_adj_beta": sb,
                                "subtype_adj_se": sse,
                                "subtype_adj_p": sp_adj,
                                "max_leverage": ml,
                                "small_sample_hc3_warning": warn_e,
                                "interpretation": _interpret_expr_rho(rho),
                            }
                        )

                    if e_rows:
                        df_e = pd.DataFrame(e_rows)
                        df_e["bh_fdr_panel"] = _bh_adjust(df_e["spearman_p"].to_numpy(dtype=np.float64))
                        df_e["bh_fdr_subtype_adj"] = _bh_adjust(
                            df_e["subtype_adj_p"].to_numpy(dtype=np.float64)
                        )
                        df_e["fdr_scope"] = (
                            f"per_drug_panel:{screen}:{drug} "
                            f"(n_markers={len(df_e)}; not cross-drug)"
                        )
                        df_e = df_e.sort_values(
                            by=["spearman_p", "marker_gene"], ascending=[True, True], na_position="last"
                        ).reset_index(drop=True)
                        if export_results:
                            expr_chunks.append(df_e)
                        p_sig = (df_e["bh_fdr_panel"] < fdr_thresh).fillna(False)
                        ea_sig = (df_e["bh_fdr_subtype_adj"] < fdr_thresh).fillna(False)
                        e_lev = df_e["max_leverage"].dropna()
                        e_adj_fdr = df_e["bh_fdr_subtype_adj"].dropna()
                        d_entry.update(
                            {
                                "expr_tested": True,
                                "expr_n_markers_tested": int(len(df_e)),
                                "expr_n_panel_fdr_sig": int(p_sig.sum()),
                                "expr_n_adj_fdr_sig": int(ea_sig.sum()),
                                "expr_n_rows_exported": int(len(df_e)) if export_results else 0,
                                "expr_n_missing_panel_sig": 0,
                                "expr_n_missing_adj_sig": 0,
                                "expr_max_leverage": float(e_lev.max()) if not e_lev.empty else None,
                                "expr_min_subtype_adj_fdr": float(e_adj_fdr.min()) if not e_adj_fdr.empty else None,
                            }
                        )

            drug_audit[drug_key] = d_entry
            if export_results:
                logger.info(
                    "Resistance [%s]: crispr_n=%d (gw_FDR<%.3g=%d, neg_nonCE=%d, adj_FDR=%d, "
                    "exported=%d, missing_gw=%d, missing_adj=%d) expr_n=%d (panel_FDR=%d)",
                    drug_key,
                    d_entry["crispr_n_overlap"],
                    fdr_thresh,
                    d_entry["crispr_n_gw_fdr_sig"],
                    d_entry["crispr_n_gw_fdr_sig_neg_non_ce"],
                    d_entry["crispr_n_adj_fdr_sig"],
                    d_entry["crispr_n_rows_exported"],
                    d_entry["crispr_n_missing_gw_sig"],
                    d_entry["crispr_n_missing_adj_sig"],
                    d_entry["expr_n_overlap"],
                    d_entry["expr_n_panel_fdr_sig"],
                )

    crispr_out = (
        pd.concat(crispr_chunks, ignore_index=True)[RES_CRISPR_OUT_COLS]
        if crispr_chunks
        else pd.DataFrame(columns=RES_CRISPR_OUT_COLS)
    )
    expr_out = (
        pd.concat(expr_chunks, ignore_index=True)[RES_EXPR_OUT_COLS]
        if expr_chunks
        else pd.DataFrame(columns=RES_EXPR_OUT_COLS)
    )
    return _sanitize_df_no_inf(crispr_out), _sanitize_df_no_inf(expr_out), drug_audit


def _compute_qc_excluded_sensitivity(
    crispr_df: pd.DataFrame,
    crispr_sarc_ids: list[str],
    screen_tables: list[dict[str, Any]],
    expr_df: pd.DataFrame | None,
    subtype_map: dict[str, str],
    prolif_series: pd.Series | None,
    *,
    mut_damaging_df: pd.DataFrame | None,
    mut_hotspot_df: pd.DataFrame | None,
    cn_df: pd.DataFrame | None,
    common_essentials: set[str],
    tcga_median_map: dict[str, float],
    config: PipelineConfig,
    min_group_size: int,
    min_corr_samples: int,
    top_hits_per_pair: int,
    baseline_alt_audit: dict[str, Any],
    baseline_drug_audit: dict[str, Any],
    excluded_id: str = QC_CONTAMINANT_MODEL_ID,
) -> dict[str, Any]:
    """Summarize SL and drug-resistance sensitivity excluding ACH-001275 (OSA 1777)."""
    in_crispr = excluded_id in set(crispr_sarc_ids)
    in_screens: dict[str, list[str]] = {}
    for tbl in screen_tables:
        mat: pd.DataFrame = tbl["matrix"]
        if not mat.empty and excluded_id in mat.index:
            present_drugs = [
                d for d in mat.columns.tolist() if pd.notna(pd.to_numeric(mat.at[excluded_id, d], errors="coerce"))
            ]
            if present_drugs:
                in_screens[str(tbl["screen"])] = present_drugs

    summary: dict[str, Any] = {
        "excluded_model_id": excluded_id,
        "excluded_note": (
            "OSA 1777 is labeled Osteosarcoma in DepMap Model.csv but carries canonical "
            "SS18::SSX2 synovial sarcoma fusion."
        ),
        "present_in_crispr_pan_sarcoma": bool(in_crispr),
        "present_in_drug_screens": in_screens,
        "sl_alterations_with_change": {},
        "positive_controls_qc_excluded": {},
        "drug_resistance_affected_drugs": {},
    }

    if not in_crispr and not in_screens:
        summary["note"] = f"{excluded_id} not present in SL or resistance cohorts; results identical."
        return summary

    qc_crispr_ids = [m for m in crispr_sarc_ids if m != excluded_id]
    if in_crispr:
        _, qc_alt_audit, qc_pc, _ = analyze_genetic_synthetic_lethality(
            crispr_df,
            qc_crispr_ids,
            subtype_map,
            prolif_series,
            mut_damaging_df=mut_damaging_df,
            mut_hotspot_df=mut_hotspot_df,
            cn_df=cn_df,
            common_essentials=common_essentials,
            tcga_median_map=tcga_median_map,
            config=config,
            min_group_size=min_group_size,
            top_hits_per_pair=top_hits_per_pair,
            export_results=False,
        )
        summary["positive_controls_qc_excluded"] = qc_pc
        for alt_name, base_e in baseline_alt_audit.items():
            qc_e = qc_alt_audit.get(alt_name, {})
            if not qc_e:
                continue
            if (
                qc_e.get("n_alt") != base_e.get("n_alt")
                or qc_e.get("n_wt") != base_e.get("n_wt")
                or qc_e.get("n_gw_fdr_sig") != base_e.get("n_gw_fdr_sig")
                or qc_e.get("n_adj_fdr_sig") != base_e.get("n_adj_fdr_sig")
            ):
                summary["sl_alterations_with_change"][alt_name] = {
                    "base_n_alt": base_e.get("n_alt"),
                    "qc_n_alt": qc_e.get("n_alt"),
                    "base_n_wt": base_e.get("n_wt"),
                    "qc_n_wt": qc_e.get("n_wt"),
                    "base_n_gw_fdr_sig": base_e.get("n_gw_fdr_sig"),
                    "qc_n_gw_fdr_sig": qc_e.get("n_gw_fdr_sig"),
                    "base_n_adj_fdr_sig": base_e.get("n_adj_fdr_sig"),
                    "qc_n_adj_fdr_sig": qc_e.get("n_adj_fdr_sig"),
                }

    # Re-run resistance only for screens/drugs where ACH-001275 appears
    affected_tables: list[dict[str, Any]] = []
    for tbl in screen_tables:
        scr = str(tbl["screen"])
        drugs = in_screens.get(scr, [])
        if not drugs:
            continue
        mat_qc = tbl["matrix"].drop(index=[excluded_id], errors="ignore")[drugs].copy()
        sarc_qc = [m for m in tbl["sarc_ids"] if m != excluded_id]
        affected_tables.append(
            {"screen": scr, "metric": tbl["metric"], "matrix": mat_qc, "sarc_ids": sarc_qc}
        )

    if affected_tables:
        _, _, qc_drug_audit = analyze_resistance_crispr_and_expression(
            affected_tables,
            crispr_df,
            qc_crispr_ids,
            expr_df,
            subtype_map,
            common_essentials,
            config,
            min_corr_samples=min_corr_samples,
            top_hits_per_pair=top_hits_per_pair,
            export_results=False,
        )
        for d_key, qc_d in qc_drug_audit.items():
            base_d = baseline_drug_audit.get(d_key, {})
            summary["drug_resistance_affected_drugs"][d_key] = {
                "base_crispr_n": base_d.get("crispr_n_overlap"),
                "qc_crispr_n": qc_d.get("crispr_n_overlap"),
                "base_crispr_n_gw_fdr_sig": base_d.get("crispr_n_gw_fdr_sig"),
                "qc_crispr_n_gw_fdr_sig": qc_d.get("crispr_n_gw_fdr_sig"),
                "base_crispr_n_adj_fdr_sig": base_d.get("crispr_n_adj_fdr_sig"),
                "qc_crispr_n_adj_fdr_sig": qc_d.get("crispr_n_adj_fdr_sig"),
                "base_expr_n": base_d.get("expr_n_overlap"),
                "qc_expr_n": qc_d.get("expr_n_overlap"),
                "base_expr_n_panel_fdr_sig": base_d.get("expr_n_panel_fdr_sig"),
                "qc_expr_n_panel_fdr_sig": qc_d.get("expr_n_panel_fdr_sig"),
            }

    return summary


def _render_summary_figure(
    sl_df: pd.DataFrame,
    expr_df: pd.DataFrame,
    out_path: Path,
    *,
    fdr_threshold: float = 0.05,
) -> bool:
    """Render clean 2-panel summary figure (300 dpi, no overlap)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 7.6), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )
    fig.patch.set_facecolor("white")

    # --- Panel A: Positive controls + top synthetic lethal / resistance hits ---
    panel_a_plotted = False
    if not sl_df.empty:
        pc_rows = sl_df[sl_df["is_positive_control"].fillna(False).astype(bool)].copy()
        neg_rows = sl_df[
            (~sl_df["is_positive_control"].fillna(False).astype(bool))
            & (~sl_df["is_common_essential"].fillna(False).astype(bool))
            & (sl_df["mean_diff"] < 0.0)
        ].sort_values(by=["bh_fdr_genome_wide", "welch_p", "mean_diff"]).head(10)
        plot_df = pd.concat([pc_rows, neg_rows], ignore_index=True).drop_duplicates(
            subset=["alteration", "gene"]
        )
        plot_df = plot_df.dropna(subset=["mean_diff"])
        if not plot_df.empty:
            plot_df = plot_df.sort_values(by="mean_diff", ascending=True).reset_index(drop=True)
            y_pos = np.arange(len(plot_df))
            labels = [
                f"{r['alteration']} -> {r['gene']}" + (" [PC]" if r["is_positive_control"] else "")
                for _, r in plot_df.iterrows()
            ]
            diffs = plot_df["mean_diff"].to_numpy(dtype=np.float64)
            lo = plot_df["ci95_low"].to_numpy(dtype=np.float64)
            hi = plot_df["ci95_high"].to_numpy(dtype=np.float64)
            err_lo = np.where(np.isfinite(lo), np.maximum(diffs - lo, 0.0), 0.0)
            err_hi = np.where(np.isfinite(hi), np.maximum(hi - diffs, 0.0), 0.0)

            colors = []
            for _, r in plot_df.iterrows():
                if bool(r["is_positive_control"]):
                    colors.append("#d97706" if float(r["mean_diff"]) > 0 else "#0f766e")
                elif float(r["bh_fdr_genome_wide"]) < fdr_threshold:
                    colors.append("#b91c1c")
                else:
                    colors.append("#2563eb")

            ax1.axvline(0.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1)
            ax1.errorbar(
                diffs,
                y_pos,
                xerr=np.vstack([err_lo, err_hi]),
                fmt="none",
                ecolor="#64748b",
                elinewidth=1.2,
                capsize=2.5,
                zorder=2,
            )
            ax1.scatter(diffs, y_pos, c=colors, s=55, edgecolor="white", linewidth=0.6, zorder=3)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(labels, fontsize=8.3)
            ax1.set_xlabel("Chronos mean_diff (Alt - WT; 95% Welch CI)", fontsize=9.5)
            ax1.set_title(
                "A. Genetic SL & Positive-Control Candidates [PC]\n(<0 = sensitive in alt, >0 = resistant)",
                fontsize=10.5,
                pad=8,
            )
            ax1.grid(axis="x", linestyle=":", alpha=0.5)
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)

            from matplotlib.lines import Line2D

            handles = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#0f766e", markersize=7, label="PC (sens <0)"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#d97706", markersize=7, label="PC (res >0)"),
                Line2D(
                    [0], [0], marker="o", color="w", markerfacecolor="#b91c1c", markersize=7,
                    label=f"Top non-CE (GW FDR<{fdr_threshold:g})",
                ),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563eb", markersize=7, label="Top non-CE (nominal)"),
            ]
            ax1.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=True, framealpha=0.9)
            panel_a_plotted = True

    if not panel_a_plotted:
        ax1.text(0.5, 0.5, "No genetic SL hits available", ha="center", va="center", fontsize=10, color="#64748b")
        ax1.set_title("A. Genetic SL & Positive-Control Candidates", fontsize=10.5, pad=8)
        ax1.set_xticks([])
        ax1.set_yticks([])

    # --- Panel B: Curated resistance expression marker Spearman rho heatmap ---
    panel_b_plotted = False
    if not expr_df.empty:
        hm = expr_df.copy()
        hm["drug_col"] = hm["screen"].astype(str) + "\n" + hm["drug_name"].astype(str)
        ordered_cols = list(dict.fromkeys(hm["drug_col"].tolist()))
        ordered_genes = [g for g in RESISTANCE_EXPRESSION_MARKERS if g in set(hm["marker_gene"].tolist())]
        piv_rho = hm.pivot(index="marker_gene", columns="drug_col", values="spearman_rho").reindex(
            index=ordered_genes, columns=ordered_cols
        )
        piv_fdr = hm.pivot(index="marker_gene", columns="drug_col", values="bh_fdr_panel").reindex(
            index=ordered_genes, columns=ordered_cols
        )
        piv_p = hm.pivot(index="marker_gene", columns="drug_col", values="spearman_p").reindex(
            index=ordered_genes, columns=ordered_cols
        )

        if not piv_rho.empty and piv_rho.notna().any().any():
            vals = piv_rho.to_numpy(dtype=np.float64)
            im = ax2.imshow(vals, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
            ax2.set_yticks(np.arange(len(ordered_genes)))
            ax2.set_yticklabels(ordered_genes, fontsize=7.6)
            ax2.set_xticks(np.arange(len(ordered_cols)))
            ax2.set_xticklabels(ordered_cols, fontsize=7.2, rotation=38, ha="right")
            ax2.set_title(
                f"B. Resistance Expression Markers (Spearman rho)\n"
                f"(+ = higher expr in resistant; * p<0.05, ** panel FDR<{fdr_threshold:g})",
                fontsize=10.5,
                pad=8,
            )

            fdr_vals = piv_fdr.to_numpy(dtype=np.float64)
            p_vals = piv_p.to_numpy(dtype=np.float64)
            for i in range(vals.shape[0]):
                for j in range(vals.shape[1]):
                    v = vals[i, j]
                    if not np.isfinite(v):
                        continue
                    mark = ""
                    if np.isfinite(fdr_vals[i, j]) and fdr_vals[i, j] < fdr_threshold:
                        mark = "**"
                    elif np.isfinite(p_vals[i, j]) and p_vals[i, j] < 0.05:
                        mark = "*"
                    txt = f"{v:+.2f}{mark}"
                    txt_color = "white" if abs(v) >= 0.48 else "#0f172a"
                    ax2.text(j, i, txt, ha="center", va="center", fontsize=5.6, color=txt_color)

            cbar = fig.colorbar(im, ax=ax2, fraction=0.032, pad=0.025)
            cbar.set_label("Spearman rho (higher drug metric = more resistant)", fontsize=8.2)
            panel_b_plotted = True

    if not panel_b_plotted:
        ax2.text(
            0.5, 0.5, "No resistance expression correlations available",
            ha="center", va="center", fontsize=10, color="#64748b",
        )
        ax2.set_title("B. Resistance Expression Markers", fontsize=10.5, pad=8)
        ax2.set_xticks([])
        ax2.set_yticks([])

    fig.suptitle(
        "Sarcoma Synthetic Lethality & Drug Resistance Mechanisms",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Sign convention: PRISM LFC & CTRP v2/GDSC2 AUC increase with resistance; "
        "CRISPR Chronos decreases with dependency (rho<0 = collateral sensitivity in resistant lines).",
        ha="center",
        fontsize=7.8,
        color="#475569",
    )
    fig.subplots_adjust(left=0.17, right=0.93, top=0.88, bottom=0.145, wspace=0.33)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return True


def _optional_sha(path: Path | None) -> str | None:
    if path is not None and path.exists() and path.is_file():
        return compute_sha256(path)
    return None


def run_analyze_synthetic_lethality(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Run Track A synthetic lethality and drug resistance / combination target analysis."""
    params = _get_sl_params(config)
    if not params["enabled"]:
        logger.info("Synthetic lethality / resistance step disabled; skipping.")
        return {}

    fdr_thresh = float(params["fdr_threshold"])
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    proc_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = proc_dir / "preprocess_summary.json"
    model_path = raw_dir / str(config.data.files.model.filename or "Model.csv")
    crispr_path = proc_dir / "crispr_matrix.csv"
    prism_mat_path = proc_dir / "prism_matrix.csv"
    prism_meta_path = proc_dir / "prism_meta.csv"

    files_cfg = config.data.files
    expr_path = raw_dir / files_cfg.omics_expression.filename if files_cfg.omics_expression.filename else None
    dam_path = raw_dir / files_cfg.omics_mutations_damaging.filename if files_cfg.omics_mutations_damaging.filename else None
    hot_path = raw_dir / files_cfg.omics_mutations_hotspot.filename if files_cfg.omics_mutations_hotspot.filename else None
    cn_path = raw_dir / files_cfg.omics_cn.filename if files_cfg.omics_cn.filename else None
    ctrp_path = raw_dir / files_cfg.ctrp_v2.filename if files_cfg.ctrp_v2.filename else None
    gdsc2_path = raw_dir / files_cfg.gdsc2.filename if files_cfg.gdsc2.filename else None
    tcga_path = raw_dir / files_cfg.tcga_sarc_tarball.filename if files_cfg.tcga_sarc_tarball.filename else None

    n_configured = len(config.statistics.biomarkers.genetic_biomarkers)

    if not summary_path.exists() or not model_path.exists():
        logger.warning("Missing preprocess_summary.json or Model.csv; writing empty SL/resistance outputs.")
        empty_sl = pd.DataFrame(columns=SL_OUT_COLS)
        empty_rc = pd.DataFrame(columns=RES_CRISPR_OUT_COLS)
        empty_re = pd.DataFrame(columns=RES_EXPR_OUT_COLS)
        empty_sl.to_csv(results_dir / "sl_genetic_dependencies.csv", index=False)
        empty_rc.to_csv(results_dir / "resistance_crispr_combinations.csv", index=False)
        empty_re.to_csv(results_dir / "resistance_expression_markers.csv", index=False)
        _render_summary_figure(
            empty_sl, empty_re, results_dir / "sl_resistance_summary.png", fdr_threshold=fdr_thresh
        )
        payload = _sanitize_json_obj(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": "skipped_missing_prerequisites",
                "fdr_threshold": fdr_thresh,
                "fdr_scope_note": _build_fdr_scope_note(0, 0),
                "sign_convention": SIGN_CONVENTION_NOTE,
                "parameters": params,
                "n_alterations_configured": n_configured,
                "n_alterations_evaluated": 0,
                "skipped_alterations": [],
                "coamplification": {},
                "export_completeness": {
                    "sl_n_missing_gw_sig": 0,
                    "sl_n_missing_adj_sig": 0,
                    "resistance_crispr_n_missing_gw_sig": 0,
                    "resistance_crispr_n_missing_adj_sig": 0,
                    "resistance_expr_n_missing_panel_sig": 0,
                    "resistance_expr_n_missing_adj_sig": 0,
                },
                "genetic_sl": {},
                "positive_controls_summary": {
                    "n_expected": int(len(POSITIVE_CONTROL_EXPECTATIONS)),
                    "n_tested": 0,
                    "n_direction_concordant_unadj": 0,
                    "n_unadj_p_lt_005": 0,
                    "n_direction_concordant_adj": 0,
                    "n_adj_p_lt_005": 0,
                },
                "positive_controls": {},
                "drug_resistance": {},
                "qc_excluded_sensitivity": {},
            }
        )
        (proc_dir / "sl_resistance_audit.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return payload

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_df = pd.read_csv(model_path, low_memory=False)
    common_essentials = {g.strip().upper() for g in summary.get("common_essentials", [])}
    crispr_sarc_ids = list(
        summary.get("cohorts", {}).get("crispr", {}).get("subtypes", {}).get("pan_sarcoma", {}).get("model_ids", [])
    )
    prism_sarc_ids = list(
        summary.get("cohorts", {}).get("prism", {}).get("subtypes", {}).get("pan_sarcoma", {}).get("model_ids", [])
    )

    subtype_map: dict[str, str] = {}
    for _, r in model_df.iterrows():
        mid = str(r.get("ModelID", "")).strip()
        dis = str(r.get("OncotreePrimaryDisease", "")).strip() if pd.notna(r.get("OncotreePrimaryDisease")) else ""
        if mid:
            subtype_map[mid] = dis or "Unknown"

    crispr_df = _load_crispr_symbol_matrix(crispr_path) if crispr_path.exists() else pd.DataFrame()

    prolif_genes = list(config.statistics.confounders.proliferation_genes)
    needed_expr_genes = {g.strip().upper() for g in prolif_genes} | set(RESISTANCE_EXPRESSION_MARKERS)
    expr_df: pd.DataFrame | None = None
    if expr_path is not None and expr_path.exists():
        expr_df = load_omics_gene_matrix(expr_path, genes=needed_expr_genes)

    prolif_series: pd.Series | None = None
    if expr_df is not None and not expr_df.empty and crispr_sarc_ids:
        prolif_series = compute_proliferation_score(expr_df, crispr_sarc_ids, prolif_genes)
        _ = build_model_covariates(model_df, crispr_sarc_ids, prolif_series)

    gen_genes = {spec.gene.strip().upper() for spec in config.statistics.biomarkers.genetic_biomarkers}
    mut_dam_df = load_omics_gene_matrix(dam_path, genes=gen_genes) if (dam_path is not None and dam_path.exists()) else None
    mut_hot_df = load_omics_gene_matrix(hot_path, genes=gen_genes) if (hot_path is not None and hot_path.exists()) else None
    cn_df = load_omics_gene_matrix(cn_path, genes=gen_genes) if (cn_path is not None and cn_path.exists()) else None

    tcga_median_map, tcga_meta = _load_tcga_sarc_median_expr(tcga_path)

    # --- Part 1: Genetic Synthetic Lethality ---
    sl_df, alt_audit, pos_ctrl_results, coamp_summary = analyze_genetic_synthetic_lethality(
        crispr_df,
        crispr_sarc_ids,
        subtype_map,
        prolif_series,
        mut_damaging_df=mut_dam_df,
        mut_hotspot_df=mut_hot_df,
        cn_df=cn_df,
        common_essentials=common_essentials,
        tcga_median_map=tcga_median_map,
        config=config,
        min_group_size=params["min_group_size"],
        top_hits_per_pair=params["top_hits_per_pair"],
        export_results=True,
    )
    sl_path = results_dir / "sl_genetic_dependencies.csv"
    sl_df.to_csv(sl_path, index=False)

    # --- Part 2: Focal Drug Resistance & Combination Hypotheses ---
    prism_focal_df, prism_focal_meta = _load_prism_focal_matrix(
        prism_mat_path, prism_meta_path, params["focal_prism_drugs"]
    )
    ctrp_focal_df, ctrp_sarc_ids, ctrp_focal_meta = _load_external_focal_matrix(
        "CTRPv2", ctrp_path, model_df, params["focal_ctrp_drugs"], config
    )
    gdsc2_focal_df, gdsc2_sarc_ids, gdsc2_focal_meta = _load_external_focal_matrix(
        "GDSC2", gdsc2_path, model_df, params["focal_gdsc_drugs"], config
    )

    screen_tables = [
        {
            "screen": "PRISM",
            "metric": "log2_fold_change (higher = more resistant)",
            "matrix": prism_focal_df,
            "sarc_ids": prism_sarc_ids,
        },
        {
            "screen": "CTRPv2",
            "metric": "auc_1_minus_aac (higher = more resistant)",
            "matrix": ctrp_focal_df,
            "sarc_ids": ctrp_sarc_ids,
        },
        {
            "screen": "GDSC2",
            "metric": "auc (higher = more resistant)",
            "matrix": gdsc2_focal_df,
            "sarc_ids": gdsc2_sarc_ids,
        },
    ]

    res_crispr_df, res_expr_df, drug_audit = analyze_resistance_crispr_and_expression(
        screen_tables,
        crispr_df,
        crispr_sarc_ids,
        expr_df,
        subtype_map,
        common_essentials,
        config,
        min_corr_samples=params["min_corr_samples"],
        top_hits_per_pair=params["top_hits_per_pair"],
        export_results=True,
    )

    res_crispr_path = results_dir / "resistance_crispr_combinations.csv"
    res_expr_path = results_dir / "resistance_expression_markers.csv"
    res_crispr_df.to_csv(res_crispr_path, index=False)
    res_expr_df.to_csv(res_expr_path, index=False)

    # --- QC-excluded sensitivity (ACH-001275 / OSA 1777) ---
    qc_sensitivity = _compute_qc_excluded_sensitivity(
        crispr_df,
        crispr_sarc_ids,
        screen_tables,
        expr_df,
        subtype_map,
        prolif_series,
        mut_damaging_df=mut_dam_df,
        mut_hotspot_df=mut_hot_df,
        cn_df=cn_df,
        common_essentials=common_essentials,
        tcga_median_map=tcga_median_map,
        config=config,
        min_group_size=params["min_group_size"],
        min_corr_samples=params["min_corr_samples"],
        top_hits_per_pair=params["top_hits_per_pair"],
        baseline_alt_audit=alt_audit,
        baseline_drug_audit=drug_audit,
    )

    fig_path = results_dir / "sl_resistance_summary.png"
    _render_summary_figure(sl_df, res_expr_df, fig_path, fdr_threshold=fdr_thresh)

    n_alt_eval = sum(1 for v in alt_audit.values() if v.get("tested"))
    skipped_alts = [
        {
            "alteration": name,
            "gene": v.get("gene"),
            "n_alt": v.get("n_alt"),
            "n_wt": v.get("n_wt"),
            "reason": v.get("skip_reason"),
        }
        for name, v in alt_audit.items()
        if not v.get("tested")
    ]
    n_drugs_eval = sum(
        1 for v in drug_audit.values() if v.get("crispr_tested") or v.get("expr_tested")
    )

    pc_tested = [v for v in pos_ctrl_results.values() if v.get("present")]
    pc_summary = {
        "n_expected": int(len(POSITIVE_CONTROL_EXPECTATIONS)),
        "n_tested": int(len(pc_tested)),
        "n_direction_concordant_unadj": sum(1 for v in pc_tested if v.get("direction_concordant_unadj") is True),
        "n_unadj_p_lt_005": sum(1 for v in pc_tested if v.get("unadj_p_lt_005") is True),
        "n_direction_concordant_adj": sum(1 for v in pc_tested if v.get("direction_concordant_adj") is True),
        "n_adj_p_lt_005": sum(1 for v in pc_tested if v.get("adj_p_lt_005") is True),
    }

    export_completeness = {
        "sl_total_rows_exported": int(len(sl_df)),
        "sl_total_gw_fdr_sig": sum(int(v.get("n_gw_fdr_sig", 0)) for v in alt_audit.values()),
        "sl_total_adj_fdr_sig": sum(int(v.get("n_adj_fdr_sig", 0)) for v in alt_audit.values()),
        "sl_n_missing_gw_sig": sum(int(v.get("n_missing_gw_sig", 0)) for v in alt_audit.values()),
        "sl_n_missing_adj_sig": sum(int(v.get("n_missing_adj_sig", 0)) for v in alt_audit.values()),
        "resistance_crispr_total_rows_exported": int(len(res_crispr_df)),
        "resistance_crispr_total_gw_fdr_sig": sum(int(v.get("crispr_n_gw_fdr_sig", 0)) for v in drug_audit.values()),
        "resistance_crispr_total_adj_fdr_sig": sum(int(v.get("crispr_n_adj_fdr_sig", 0)) for v in drug_audit.values()),
        "resistance_crispr_n_missing_gw_sig": sum(int(v.get("crispr_n_missing_gw_sig", 0)) for v in drug_audit.values()),
        "resistance_crispr_n_missing_adj_sig": sum(int(v.get("crispr_n_missing_adj_sig", 0)) for v in drug_audit.values()),
        "resistance_expr_total_rows_exported": int(len(res_expr_df)),
        "resistance_expr_total_panel_fdr_sig": sum(int(v.get("expr_n_panel_fdr_sig", 0)) for v in drug_audit.values()),
        "resistance_expr_total_adj_fdr_sig": sum(int(v.get("expr_n_adj_fdr_sig", 0)) for v in drug_audit.values()),
        "resistance_expr_n_missing_panel_sig": sum(int(v.get("expr_n_missing_panel_sig", 0)) for v in drug_audit.values()),
        "resistance_expr_n_missing_adj_sig": sum(int(v.get("expr_n_missing_adj_sig", 0)) for v in drug_audit.values()),
    }

    tcga_matched_in_sl = int(sl_df["tcga_sarc_median_log2_rsem"].notna().sum()) if not sl_df.empty else 0

    audit_payload = _sanitize_json_obj(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "fdr_threshold": fdr_thresh,
            "fdr_scope_note": _build_fdr_scope_note(n_alt_eval, n_drugs_eval),
            "sign_convention": SIGN_CONVENTION_NOTE,
            "parameters": params,
            "n_alterations_configured": int(n_configured),
            "n_alterations_evaluated": int(n_alt_eval),
            "skipped_alterations": skipped_alts,
            "input_provenance": {
                "crispr_matrix": {"filename": crispr_path.name, "sha256": _optional_sha(crispr_path)},
                "prism_matrix": {"filename": prism_mat_path.name, "sha256": _optional_sha(prism_mat_path)},
                "omics_expression": {
                    "filename": expr_path.name if expr_path else None,
                    "sha256": _optional_sha(expr_path),
                },
                "omics_mutations_damaging": {
                    "filename": dam_path.name if dam_path else None,
                    "sha256": _optional_sha(dam_path),
                },
                "omics_mutations_hotspot": {
                    "filename": hot_path.name if hot_path else None,
                    "sha256": _optional_sha(hot_path),
                },
                "omics_cn": {
                    "filename": cn_path.name if cn_path else None,
                    "sha256": _optional_sha(cn_path),
                },
                "ctrp_v2": {
                    "filename": ctrp_path.name if ctrp_path else None,
                    "sha256": _optional_sha(ctrp_path),
                },
                "gdsc2": {
                    "filename": gdsc2_path.name if gdsc2_path else None,
                    "sha256": _optional_sha(gdsc2_path),
                },
                "tcga_sarc_tarball": {
                    "filename": tcga_path.name if tcga_path else None,
                    "sha256": _optional_sha(tcga_path),
                },
            },
            "cohorts": {
                "n_crispr_pan_sarcoma": int(len([m for m in crispr_sarc_ids if m in crispr_df.index])),
                "n_prism_pan_sarcoma": int(len(prism_sarc_ids)),
                "n_common_essentials": int(len(common_essentials)),
                "tcga_sarc_expression": tcga_meta,
                "n_tcga_sarc_rows_matched_in_sl_csv": tcga_matched_in_sl,
            },
            "coamplification": coamp_summary,
            "export_completeness": export_completeness,
            "drug_screens": {
                "PRISM": prism_focal_meta,
                "CTRPv2": ctrp_focal_meta,
                "GDSC2": gdsc2_focal_meta,
            },
            "genetic_sl": alt_audit,
            "positive_controls_summary": pc_summary,
            "positive_controls": pos_ctrl_results,
            "drug_resistance": drug_audit,
            "qc_excluded_sensitivity": qc_sensitivity,
            "outputs": {
                "sl_genetic_dependencies_csv": str(sl_path.relative_to(base_dir)),
                "resistance_crispr_combinations_csv": str(res_crispr_path.relative_to(base_dir)),
                "resistance_expression_markers_csv": str(res_expr_path.relative_to(base_dir)),
                "sl_resistance_summary_png": str(fig_path.relative_to(base_dir)),
            },
        }
    )

    audit_path = proc_dir / "sl_resistance_audit.json"
    audit_path.write_text(json.dumps(audit_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.info(
        "SL/Resistance complete: alts=%d/%d evaluated (skipped=%d), "
        "PC unadj_dir=%d/%d unadj_p<0.05=%d/%d adj_dir=%d/%d adj_p<0.05=%d/%d, "
        "missing_adj_sig=(sl:%d, res_crispr:%d)",
        n_alt_eval,
        n_configured,
        len(skipped_alts),
        pc_summary["n_direction_concordant_unadj"],
        pc_summary["n_tested"],
        pc_summary["n_unadj_p_lt_005"],
        pc_summary["n_tested"],
        pc_summary["n_direction_concordant_adj"],
        pc_summary["n_tested"],
        pc_summary["n_adj_p_lt_005"],
        pc_summary["n_tested"],
        export_completeness["sl_n_missing_adj_sig"],
        export_completeness["resistance_crispr_n_missing_adj_sig"],
    )
    return audit_payload
