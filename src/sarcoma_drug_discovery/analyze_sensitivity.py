"""Step 4j: Reproducible sensitivity & robustness checks for key review findings."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.analyze_confounders import (
    build_model_covariates,
    compute_confounder_stats_for_matrix,
    compute_proliferation_score,
    load_omics_gene_matrix,
)
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.preprocess import parse_gene_column

logger = logging.getLogger(__name__)

DEFAULT_SPOTLIGHT_DRUGS: tuple[str, ...] = (
    "MELPHALAN",
    "METHOTREXATE",
    "TRIFLURIDINE",
    "TALAZOPARIB",
    "NIRAPARIB",
    "TOPOTECAN",
    "VORELOXIN",
    "OLAPARIB",
)

DEFAULT_GPX4_PANEL_GENES: tuple[str, ...] = (
    "GPX4",
    "PSTK",
    "SEPSECS",
    "TXNRD1",
    "GLRX3",
    "FXN",
    "ZEB2",
    "SECISBP2",
    "EEFSEC",
    "SEPHS2",
)

DEFAULT_OSTEO_QC_PANEL_GENES: tuple[str, ...] = (
    "SS18",
    "BRD9",
    "SMARCA4",
    "GPX4",
    "PSTK",
    "FXN",
    "SEPSECS",
    "TXNRD1",
    "ZEB2",
)

OVERLAP_COLS: list[str] = [
    "cohort",
    "drug_name",
    "n_primary",
    "n_secondary",
    "n_overlap",
    "overlap_rate_of_secondary",
    "sec_n_sarcoma",
    "sec_auc_diff",
    "sec_auc_p_value",
    "sec_auc_mwu_p",
    "sec_auc_fdr",
    "sec_ic50_sarcoma_median_uM",
    "sec_validated",
    "sec_fdr_validated",
]

SLFN11_COLS: list[str] = [
    "drug_name",
    "compound_key",
    "n_all",
    "spearman_rho_all",
    "spearman_p_all",
    "n_ewing",
    "spearman_rho_ewing",
    "spearman_p_ewing",
    "n_non_ewing",
    "spearman_rho_non_ewing",
    "spearman_p_non_ewing",
    "subtype_adj_beta",
    "subtype_adj_p",
    "panel_bh_fdr_all",
    "panel_bh_fdr_subtype_adj",
    "fdr_scope",
    "in_biomarker_csv",
    "biomarker_csv_note",
]

GPX4_EXCL_COLS: list[str] = [
    "gene_symbol",
    "feature",
    "n_pan",
    "n_no_ewing",
    "n_control",
    "pan_mean_diff",
    "pan_welch_p",
    "no_ewing_mean",
    "control_mean",
    "no_ewing_mean_diff",
    "no_ewing_ci95_low",
    "no_ewing_ci95_high",
    "no_ewing_welch_p",
    "no_ewing_tech_adj_beta",
    "no_ewing_tech_adj_p",
    "no_ewing_full_adj_beta",
    "no_ewing_full_adj_p",
    "no_ewing_adherent_mean_diff",
    "no_ewing_panel_bh_fdr_welch",
    "no_ewing_panel_bh_fdr_hc3_full",
    "fdr_scope",
    "mean_ewing",
    "mean_ups",
    "mean_synovial",
    "mean_osteo",
    "mean_lipo",
    "mean_rms",
]

OSTEO_QC_COLS: list[str] = [
    "gene_symbol",
    "feature",
    "excluded_model_ids",
    "n_all",
    "n_excl",
    "n_control",
    "ctrl_mean",
    "mean_all",
    "diff_all",
    "welch_p_all",
    "mean_excl",
    "diff_excl",
    "ci95_low_excl",
    "ci95_high_excl",
    "welch_p_excl",
    "delta_mean",
    "panel_bh_fdr_excl",
    "fdr_scope",
]

_SUBTYPE_SLUG_TO_COL: tuple[tuple[str, str], ...] = (
    ("ewing_sarcoma", "mean_ewing"),
    ("undifferentiated_pleomorphic_sarcoma_malignant", "mean_ups"),
    ("synovial_sarcoma", "mean_synovial"),
    ("osteosarcoma", "mean_osteo"),
    ("liposarcoma", "mean_lipo"),
    ("rhabdomyosarcoma", "mean_rms"),
)


def _welch_diff_ci95(x_vals: np.ndarray, y_vals: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean_diff, ci95_low, ci95_high, welch_p) for x - y."""
    x = x_vals[np.isfinite(x_vals)]
    y = y_vals[np.isfinite(y_vals)]
    n1, n2 = x.size, y.size
    if n1 < 1 or n2 < 1:
        return np.nan, np.nan, np.nan, np.nan
    diff = float(np.mean(x) - np.mean(y))
    if n1 < 2 or n2 < 2:
        return diff, np.nan, np.nan, np.nan
    v1 = float(np.var(x, ddof=1))
    v2 = float(np.var(y, ddof=1))
    se2 = v1 / n1 + v2 / n2
    if not np.isfinite(se2) or se2 <= 1e-24:
        p = 1.0 if np.isclose(diff, 0.0, atol=1e-12) else 0.0
        return diff, diff, diff, p
    se = float(np.sqrt(se2))
    denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
    df = float((se2**2) / denom) if denom > 0 else float(n1 + n2 - 2)
    t_crit = float(stats.t.ppf(0.975, df))
    t_stat = diff / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    p_val = min(max(p_val, 0.0), 1.0) if np.isfinite(p_val) else 1.0
    return diff, diff - t_crit * se, diff + t_crit * se, p_val


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if xv.size < 3 or np.allclose(xv, xv[0]) or np.allclose(yv, yv[0]):
        return np.nan, np.nan
    res = stats.spearmanr(xv, yv)
    rho = float(res.statistic) if np.isfinite(res.statistic) else np.nan
    p = float(res.pvalue) if np.isfinite(res.pvalue) else np.nan
    return rho, p


def _bh_adjust(p_values: Sequence[float]) -> list[float]:
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(arr)
    if np.any(ok):
        _, adj, _, _ = multipletests(np.clip(arr[ok], 0.0, 1.0), method="fdr_bh")
        out[ok] = adj
    return [float(v) if np.isfinite(v) else np.nan for v in out]


def _resolve_spotlight_drugs(
    dossier_audit: dict[str, Any],
    prism_meta: pd.DataFrame,
    sec_df: pd.DataFrame,
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for d in dossier_audit.get("dossiers", []):
        name = str(d.get("drug_name", "") or "").strip().upper()
        if name and name not in seen:
            ordered.append(name)
            seen.add(name)
    for name in DEFAULT_SPOTLIGHT_DRUGS:
        if name not in seen:
            ordered.append(name)
            seen.add(name)

    available: set[str] = set()
    if not prism_meta.empty and "drug_name" in prism_meta.columns:
        available |= set(prism_meta["drug_name"].dropna().astype(str).str.strip().str.upper())
    if not sec_df.empty and "name" in sec_df.columns:
        available |= set(sec_df["name"].dropna().astype(str).str.strip().str.upper())
    return [d for d in ordered if d in available] if available else []


def _find_gene_feature_map(crispr_matrix: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for col in crispr_matrix.columns:
        sym, _ = parse_gene_column(str(col))
        if sym and sym not in mapping:
            mapping[sym] = str(col)
    return mapping


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def compute_primary_secondary_overlap(
    drugs: Sequence[str],
    cohorts_prism: dict[str, Any],
    prism_matrix: pd.DataFrame,
    prism_meta: pd.DataFrame,
    sec_raw_df: pd.DataFrame,
    sec_summary_by_cohort: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute exact Primary vs Secondary cell-line overlap per drug and cohort."""
    if not drugs or prism_matrix.empty or prism_meta.empty or sec_raw_df.empty:
        return pd.DataFrame(columns=OVERLAP_COLS)
    if "depmap_id" not in sec_raw_df.columns or "name" not in sec_raw_df.columns:
        return pd.DataFrame(columns=OVERLAP_COLS)

    subtypes = cohorts_prism.get("subtypes", {})
    meta_upper = prism_meta["drug_name"].fillna("").astype(str).str.strip().str.upper()
    if "auc" in sec_raw_df.columns:
        sec_df_use = sec_raw_df[pd.to_numeric(sec_raw_df["auc"], errors="coerce").notna()]
    else:
        sec_df_use = sec_raw_df
    sec_names_upper = sec_df_use["name"].fillna("").astype(str).str.strip().str.upper()
    sec_ids_series = sec_df_use["depmap_id"].dropna().astype(str).str.strip()

    rows: list[dict[str, Any]] = []
    for cohort in ("ewing_sarcoma", "pan_sarcoma"):
        if cohort not in subtypes:
            continue
        cohort_ids = set(str(x).strip() for x in subtypes[cohort].get("model_ids", []))
        sec_sum = sec_summary_by_cohort.get(cohort, pd.DataFrame())
        sec_lookup: dict[str, pd.Series] = {}
        if not sec_sum.empty and "drug_name" in sec_sum.columns:
            for _, r in sec_sum.iterrows():
                nm = str(r.get("drug_name", "") or "").strip().upper()
                if nm and nm not in sec_lookup:
                    sec_lookup[nm] = r

        for drug in drugs:
            cks = prism_meta.loc[meta_upper == drug, "compound_key"].dropna().astype(str).tolist()
            p_ids: set[str] = set()
            for ck in cks:
                if ck in prism_matrix.columns:
                    vals = prism_matrix[ck].dropna()
                    p_ids |= set(vals.index.astype(str).str.strip())
            p_cov = p_ids & cohort_ids

            s_mask = sec_names_upper == drug
            s_ids = set(sec_ids_series.loc[sec_ids_series.index.intersection(sec_df_use.index[s_mask])])
            s_cov = s_ids & cohort_ids
            ov = p_cov & s_cov
            rate = float(len(ov) / len(s_cov)) if len(s_cov) > 0 else np.nan

            sr = sec_lookup.get(drug)
            rows.append(
                {
                    "cohort": cohort,
                    "drug_name": drug,
                    "n_primary": int(len(p_cov)),
                    "n_secondary": int(len(s_cov)),
                    "n_overlap": int(len(ov)),
                    "overlap_rate_of_secondary": rate,
                    "sec_n_sarcoma": int(sr["sec_n_sarcoma"]) if sr is not None and pd.notna(sr.get("sec_n_sarcoma")) else np.nan,
                    "sec_auc_diff": float(sr["sec_auc_diff"]) if sr is not None and pd.notna(sr.get("sec_auc_diff")) else np.nan,
                    "sec_auc_p_value": float(sr["sec_auc_p_value"]) if sr is not None and pd.notna(sr.get("sec_auc_p_value")) else np.nan,
                    "sec_auc_mwu_p": float(sr["sec_auc_mwu_p"]) if sr is not None and pd.notna(sr.get("sec_auc_mwu_p")) else np.nan,
                    "sec_auc_fdr": float(sr["sec_auc_fdr"]) if sr is not None and pd.notna(sr.get("sec_auc_fdr")) else np.nan,
                    "sec_ic50_sarcoma_median_uM": (
                        float(sr["sec_ic50_sarcoma_median_uM"])
                        if sr is not None and pd.notna(sr.get("sec_ic50_sarcoma_median_uM"))
                        else np.nan
                    ),
                    "sec_validated": bool(sr["sec_validated"]) if sr is not None and pd.notna(sr.get("sec_validated")) else pd.NA,
                    "sec_fdr_validated": (
                        bool(sr["sec_fdr_validated"])
                        if sr is not None and pd.notna(sr.get("sec_fdr_validated"))
                        else pd.NA
                    ),
                }
            )
    return pd.DataFrame(rows, columns=OVERLAP_COLS)


def compute_slfn11_stratified(
    drugs: Sequence[str],
    pan_prism_ids: Sequence[str],
    prism_matrix: pd.DataFrame,
    prism_meta: pd.DataFrame,
    expr_sym: pd.DataFrame,
    model_df: pd.DataFrame,
    bm_expr_df: pd.DataFrame,
    pan_drugs_all_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute SLFN11 Spearman correlations (All / Ewing / Non-Ewing) and subtype-adjusted HC3 OLS."""
    if not drugs or prism_matrix.empty or prism_meta.empty or expr_sym.empty or "SLFN11" not in expr_sym.columns:
        return pd.DataFrame(columns=SLFN11_COLS)

    m_df = model_df.copy()
    m_df["ModelID"] = m_df["ModelID"].astype(str).str.strip()
    m_df = m_df.drop_duplicates(subset=["ModelID"]).set_index("ModelID")

    meta_upper = prism_meta["drug_name"].fillna("").astype(str).str.strip().str.upper()
    pan_ids = [str(x).strip() for x in pan_prism_ids if str(x).strip() in prism_matrix.index and str(x).strip() in expr_sym.index]

    bm_present: set[str] = set()
    if not bm_expr_df.empty and {"biomarker_gene", "drug_name"}.issubset(bm_expr_df.columns):
        sub_bm = bm_expr_df[bm_expr_df["biomarker_gene"].astype(str).str.upper() == "SLFN11"]
        bm_present = set(sub_bm["drug_name"].dropna().astype(str).str.strip().str.upper())

    pan_drug_lookup: dict[str, pd.Series] = {}
    if not pan_drugs_all_df.empty and "drug_name" in pan_drugs_all_df.columns:
        for _, r in pan_drugs_all_df.iterrows():
            nm = str(r.get("drug_name", "") or "").strip().upper()
            if nm and nm not in pan_drug_lookup:
                pan_drug_lookup[nm] = r

    rows: list[dict[str, Any]] = []
    for drug in drugs:
        cks = prism_meta.loc[meta_upper == drug, "compound_key"].dropna().astype(str).tolist()
        ck = next((c for c in cks if c in prism_matrix.columns), None)
        if ck is None:
            continue

        df_d = pd.DataFrame(
            {
                "slfn11": pd.to_numeric(expr_sym.loc[pan_ids, "SLFN11"], errors="coerce"),
                "prism": pd.to_numeric(prism_matrix.loc[pan_ids, ck], errors="coerce"),
                "subtype": m_df["OncotreePrimaryDisease"].reindex(pan_ids).fillna("Unknown").astype(str),
            }
        ).dropna(subset=["slfn11", "prism"])
        n_all = len(df_d)
        if n_all < 3:
            continue

        is_ew = df_d["subtype"].str.strip().str.lower() == "ewing sarcoma"
        df_ew = df_d[is_ew]
        df_non = df_d[~is_ew]

        rho_all, p_all = _safe_spearman(df_d["slfn11"].to_numpy(), df_d["prism"].to_numpy())
        rho_ew, p_ew = _safe_spearman(df_ew["slfn11"].to_numpy(), df_ew["prism"].to_numpy())
        rho_non, p_non = _safe_spearman(df_non["slfn11"].to_numpy(), df_non["prism"].to_numpy())

        adj_beta = np.nan
        adj_p = np.nan
        # Drop singleton subtypes (exact fixed-effect absorption: leverage=1, zero df for slope).
        sub_counts = df_d["subtype"].value_counts()
        df_ols = df_d[df_d["subtype"].map(sub_counts) >= 2]
        if (
            len(df_ols) >= 5
            and df_ols["subtype"].nunique() >= 2
            and not np.allclose(df_ols["slfn11"], df_ols["slfn11"].iloc[0])
        ):
            X = pd.get_dummies(df_ols[["slfn11", "subtype"]], columns=["subtype"], drop_first=True, dtype=float)
            X = sm.add_constant(X, has_constant="add")
            try:
                fit = sm.OLS(df_ols["prism"].to_numpy(dtype=float), X.to_numpy(dtype=float)).fit(cov_type="HC3")
                slfn_idx = list(X.columns).index("slfn11")
                b_raw = float(fit.params[slfn_idx])
                p_raw = float(fit.pvalues[slfn_idx])
                if np.isfinite(b_raw) and np.isfinite(p_raw):
                    adj_beta = b_raw
                    adj_p = min(max(p_raw, 0.0), 1.0)
            except Exception as exc:
                logger.warning("Subtype-adjusted HC3 OLS failed for %s: %s", drug, exc)

        in_bm = drug in bm_present
        if in_bm:
            note = "present"
        else:
            dr = pan_drug_lookup.get(drug)
            if dr is not None and bool(dr.get("is_topical_or_non_systemic", False)):
                note = "excluded_non_systemic_route_filter"
            elif dr is not None and bool(dr.get("is_pan_toxic", False)):
                note = "excluded_pan_toxic_or_filter"
            elif dr is not None and not bool(dr.get("is_approved", False)):
                note = "excluded_clinical_filter"
            else:
                note = "excluded_by_non_systemic_or_clinical_filter"

        rows.append(
            {
                "drug_name": drug,
                "compound_key": ck,
                "n_all": int(n_all),
                "spearman_rho_all": rho_all,
                "spearman_p_all": p_all,
                "n_ewing": int(len(df_ew)),
                "spearman_rho_ewing": rho_ew,
                "spearman_p_ewing": p_ew,
                "n_non_ewing": int(len(df_non)),
                "spearman_rho_non_ewing": rho_non,
                "spearman_p_non_ewing": p_non,
                "subtype_adj_beta": adj_beta,
                "subtype_adj_p": adj_p,
                "panel_bh_fdr_all": np.nan,
                "panel_bh_fdr_subtype_adj": np.nan,
                "fdr_scope": "",
                "in_biomarker_csv": in_bm,
                "biomarker_csv_note": note,
            }
        )

    if not rows:
        return pd.DataFrame(columns=SLFN11_COLS)
    df_out = pd.DataFrame(rows, columns=SLFN11_COLS)
    k = len(df_out)
    df_out["panel_bh_fdr_all"] = _bh_adjust(df_out["spearman_p_all"].to_numpy(dtype=float))
    df_out["panel_bh_fdr_subtype_adj"] = _bh_adjust(df_out["subtype_adj_p"].to_numpy(dtype=float))
    df_out["fdr_scope"] = f"targeted_drug_panel_BH_FDR (k={k}; not transcriptome-wide)"
    return df_out


def compute_gpx4_ewing_excluded(
    crispr_matrix: pd.DataFrame,
    cohorts_crispr: dict[str, Any],
    covariates_df: pd.DataFrame,
    config: PipelineConfig,
    genes: Sequence[str] = DEFAULT_GPX4_PANEL_GENES,
) -> pd.DataFrame:
    """Run Ewing-excluded Welch (95% CI) and HC3 confounder-adjusted sensitivity on GPX4/seleno axis."""
    if crispr_matrix.empty:
        return pd.DataFrame(columns=GPX4_EXCL_COLS)

    subtypes = cohorts_crispr.get("subtypes", {})
    pan_ids = [str(x).strip() for x in subtypes.get("pan_sarcoma", {}).get("model_ids", []) if str(x).strip() in crispr_matrix.index]
    ewing_set = set(str(x).strip() for x in subtypes.get("ewing_sarcoma", {}).get("model_ids", []))
    no_ewing_ids = [m for m in pan_ids if m not in ewing_set]
    ctrl_ids = [str(x).strip() for x in cohorts_crispr.get("control_ids", []) if str(x).strip() in crispr_matrix.index]

    if not no_ewing_ids or not ctrl_ids:
        return pd.DataFrame(columns=GPX4_EXCL_COLS)

    feat_map = _find_gene_feature_map(crispr_matrix)
    present_pairs = [(g, feat_map[g]) for g in genes if g in feat_map]
    if not present_pairs:
        return pd.DataFrame(columns=GPX4_EXCL_COLS)

    feat_cols = [c for _, c in present_pairs]
    use_prolif = (
        not covariates_df.empty
        and "proliferation_score" in covariates_df.columns
        and bool(covariates_df["proliferation_score"].notna().sum() >= 3)
    )
    hc3_df = compute_confounder_stats_for_matrix(
        crispr_matrix[feat_cols],
        no_ewing_ids,
        ctrl_ids,
        covariates_df,
        config,
        use_proliferation=use_prolif,
    )
    hc3_lookup: dict[str, pd.Series] = {}
    if not hc3_df.empty and "feature" in hc3_df.columns:
        for _, r in hc3_df.iterrows():
            hc3_lookup[str(r["feature"])] = r

    rows: list[dict[str, Any]] = []
    for gene, col in present_pairs:
        y_pan = pd.to_numeric(crispr_matrix.loc[pan_ids, col], errors="coerce").dropna().to_numpy(dtype=float)
        y_noew = pd.to_numeric(crispr_matrix.loc[no_ewing_ids, col], errors="coerce").dropna().to_numpy(dtype=float)
        y_ctrl = pd.to_numeric(crispr_matrix.loc[ctrl_ids, col], errors="coerce").dropna().to_numpy(dtype=float)

        pan_diff, _, _, pan_p = _welch_diff_ci95(y_pan, y_ctrl)
        noew_diff, ci_lo, ci_hi, noew_p = _welch_diff_ci95(y_noew, y_ctrl)
        hr = hc3_lookup.get(col)

        rec: dict[str, Any] = {
            "gene_symbol": gene,
            "feature": col,
            "n_pan": int(y_pan.size),
            "n_no_ewing": int(y_noew.size),
            "n_control": int(y_ctrl.size),
            "pan_mean_diff": pan_diff,
            "pan_welch_p": pan_p,
            "no_ewing_mean": float(np.mean(y_noew)) if y_noew.size else np.nan,
            "control_mean": float(np.mean(y_ctrl)) if y_ctrl.size else np.nan,
            "no_ewing_mean_diff": noew_diff,
            "no_ewing_ci95_low": ci_lo,
            "no_ewing_ci95_high": ci_hi,
            "no_ewing_welch_p": noew_p,
            "no_ewing_tech_adj_beta": float(hr["tech_adj_beta"]) if hr is not None and pd.notna(hr.get("tech_adj_beta")) else np.nan,
            "no_ewing_tech_adj_p": float(hr["tech_adj_p"]) if hr is not None and pd.notna(hr.get("tech_adj_p")) else np.nan,
            "no_ewing_full_adj_beta": float(hr["full_adj_beta"]) if hr is not None and pd.notna(hr.get("full_adj_beta")) else np.nan,
            "no_ewing_full_adj_p": float(hr["full_adj_p"]) if hr is not None and pd.notna(hr.get("full_adj_p")) else np.nan,
            "no_ewing_adherent_mean_diff": (
                float(hr["adherent_mean_diff"]) if hr is not None and pd.notna(hr.get("adherent_mean_diff")) else np.nan
            ),
            "no_ewing_panel_bh_fdr_welch": np.nan,
            "no_ewing_panel_bh_fdr_hc3_full": np.nan,
            "fdr_scope": "",
        }
        for slug, out_col in _SUBTYPE_SLUG_TO_COL:
            s_ids = [str(x).strip() for x in subtypes.get(slug, {}).get("model_ids", []) if str(x).strip() in crispr_matrix.index]
            if s_ids:
                sv = pd.to_numeric(crispr_matrix.loc[s_ids, col], errors="coerce").dropna().to_numpy(dtype=float)
                rec[out_col] = float(np.mean(sv)) if sv.size else np.nan
            else:
                rec[out_col] = np.nan
        rows.append(rec)

    df_out = pd.DataFrame(rows, columns=GPX4_EXCL_COLS)
    k = len(df_out)
    df_out["no_ewing_panel_bh_fdr_welch"] = _bh_adjust(df_out["no_ewing_welch_p"].to_numpy(dtype=float))
    df_out["no_ewing_panel_bh_fdr_hc3_full"] = _bh_adjust(df_out["no_ewing_full_adj_p"].to_numpy(dtype=float))
    df_out["fdr_scope"] = f"targeted_gene_panel_BH_FDR (k={k}; not genome-wide)"
    return df_out


def compute_osteosarcoma_qc_excluded(
    crispr_matrix: pd.DataFrame,
    cohorts_crispr: dict[str, Any],
    fusion_catalog_df: pd.DataFrame,
    genes: Sequence[str] = DEFAULT_OSTEO_QC_PANEL_GENES,
) -> pd.DataFrame:
    """Compare Osteosarcoma CRISPR dependencies before vs after excluding discordant QC lines."""
    if crispr_matrix.empty:
        return pd.DataFrame(columns=OSTEO_QC_COLS)

    subtypes = cohorts_crispr.get("subtypes", {})
    os_ids = [str(x).strip() for x in subtypes.get("osteosarcoma", {}).get("model_ids", []) if str(x).strip() in crispr_matrix.index]
    ctrl_ids = [str(x).strip() for x in cohorts_crispr.get("control_ids", []) if str(x).strip() in crispr_matrix.index]
    if not os_ids or not ctrl_ids:
        return pd.DataFrame(columns=OSTEO_QC_COLS)

    excluded: list[str] = []
    if not fusion_catalog_df.empty and {"ModelID", "OncotreePrimaryDisease", "concordance_flag"}.issubset(fusion_catalog_df.columns):
        disc = fusion_catalog_df[
            (fusion_catalog_df["OncotreePrimaryDisease"].astype(str).str.strip().str.lower() == "osteosarcoma")
            & (fusion_catalog_df["concordance_flag"].astype(str).str.contains("Discordant", case=False, na=False))
        ]
        excluded = [str(x).strip() for x in disc["ModelID"].dropna().tolist() if str(x).strip() in os_ids]
    elif "ACH-001275" in os_ids:
        excluded = ["ACH-001275"]

    excl_set = set(excluded)
    os_clean = [m for m in os_ids if m not in excl_set]
    if not os_clean:
        return pd.DataFrame(columns=OSTEO_QC_COLS)

    feat_map = _find_gene_feature_map(crispr_matrix)
    present_pairs = [(g, feat_map[g]) for g in genes if g in feat_map]
    if not present_pairs:
        return pd.DataFrame(columns=OSTEO_QC_COLS)

    excl_label = ",".join(sorted(excl_set)) if excl_set else "none"
    rows: list[dict[str, Any]] = []
    for gene, col in present_pairs:
        y_all = pd.to_numeric(crispr_matrix.loc[os_ids, col], errors="coerce").dropna().to_numpy(dtype=float)
        y_cln = pd.to_numeric(crispr_matrix.loc[os_clean, col], errors="coerce").dropna().to_numpy(dtype=float)
        y_ctrl = pd.to_numeric(crispr_matrix.loc[ctrl_ids, col], errors="coerce").dropna().to_numpy(dtype=float)

        diff_all, _, _, p_all = _welch_diff_ci95(y_all, y_ctrl)
        diff_cln, ci_lo, ci_hi, p_cln = _welch_diff_ci95(y_cln, y_ctrl)
        m_all = float(np.mean(y_all)) if y_all.size else np.nan
        m_cln = float(np.mean(y_cln)) if y_cln.size else np.nan
        rows.append(
            {
                "gene_symbol": gene,
                "feature": col,
                "excluded_model_ids": excl_label,
                "n_all": int(y_all.size),
                "n_excl": int(y_cln.size),
                "n_control": int(y_ctrl.size),
                "ctrl_mean": float(np.mean(y_ctrl)) if y_ctrl.size else np.nan,
                "mean_all": m_all,
                "diff_all": diff_all,
                "welch_p_all": p_all,
                "mean_excl": m_cln,
                "diff_excl": diff_cln,
                "ci95_low_excl": ci_lo,
                "ci95_high_excl": ci_hi,
                "welch_p_excl": p_cln,
                "delta_mean": (m_cln - m_all) if (np.isfinite(m_cln) and np.isfinite(m_all)) else np.nan,
                "panel_bh_fdr_excl": np.nan,
                "fdr_scope": "",
            }
        )

    df_out = pd.DataFrame(rows, columns=OSTEO_QC_COLS)
    k = len(df_out)
    df_out["panel_bh_fdr_excl"] = _bh_adjust(df_out["welch_p_excl"].to_numpy(dtype=float))
    df_out["fdr_scope"] = f"targeted_gene_panel_BH_FDR (k={k}; not genome-wide)"
    return df_out


def run_analyze_sensitivity(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Run all reproducible sensitivity analyses and write CSVs + audit JSON."""
    base_dir = Path(base_dir).resolve()
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    summary_path = proc_dir / "preprocess_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing preprocess summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cohorts = summary["cohorts"]
    cohorts_crispr = cohorts["crispr"]
    cohorts_prism = cohorts["prism"]

    dossier_audit_path = proc_dir / "dossier_audit.json"
    dossier_audit = (
        json.loads(dossier_audit_path.read_text(encoding="utf-8"))
        if dossier_audit_path.exists()
        else {}
    )

    prism_matrix = _read_optional_csv(proc_dir / "prism_matrix.csv")
    if not prism_matrix.empty:
        prism_matrix = prism_matrix.set_index(prism_matrix.columns[0])
        prism_matrix.index = prism_matrix.index.astype(str).str.strip()
    prism_meta = _read_optional_csv(proc_dir / "prism_meta.csv")
    crispr_matrix = _read_optional_csv(proc_dir / "crispr_matrix.csv")
    if not crispr_matrix.empty:
        crispr_matrix = crispr_matrix.set_index(crispr_matrix.columns[0])
        crispr_matrix.index = crispr_matrix.index.astype(str).str.strip()

    model_fn = config.data.files.model.filename
    model_df = _read_optional_csv(raw_dir / model_fn) if model_fn else pd.DataFrame()
    sec_fn = config.data.files.prism_secondary.filename
    sec_raw_df = _read_optional_csv(raw_dir / sec_fn) if sec_fn else pd.DataFrame()

    expr_fn = config.data.files.omics_expression.filename
    expr_sym = load_omics_gene_matrix(raw_dir / expr_fn) if (expr_fn and (raw_dir / expr_fn).exists()) else pd.DataFrame()

    spotlight_drugs = _resolve_spotlight_drugs(dossier_audit, prism_meta, sec_raw_df)

    # 1. Primary vs Secondary cell-line overlap.
    sec_summary_by_cohort: dict[str, pd.DataFrame] = {}
    for cohort in ("ewing_sarcoma", "pan_sarcoma"):
        sec_summary_by_cohort[cohort] = _read_optional_csv(results_dir / f"drug_secondary_summary_{cohort}.csv")
    overlap_df = compute_primary_secondary_overlap(
        spotlight_drugs,
        cohorts_prism,
        prism_matrix,
        prism_meta,
        sec_raw_df,
        sec_summary_by_cohort,
    )
    overlap_path = results_dir / "sensitivity_primary_secondary_overlap.csv"
    overlap_df.to_csv(overlap_path, index=False)

    # 2. SLFN11 subtype-stratified & adjusted analysis.
    pan_prism_ids = cohorts_prism.get("subtypes", {}).get("pan_sarcoma", {}).get("model_ids", [])
    bm_expr_df = _read_optional_csv(results_dir / "biomarker_expression_drug_correlations.csv")
    pan_drugs_all_df = _read_optional_csv(results_dir / "drug_candidates_all_pan_sarcoma.csv")
    slfn_df = compute_slfn11_stratified(
        spotlight_drugs,
        pan_prism_ids,
        prism_matrix,
        prism_meta,
        expr_sym,
        model_df,
        bm_expr_df,
        pan_drugs_all_df,
    )
    slfn_path = results_dir / "sensitivity_slfn11_stratified.csv"
    slfn_df.to_csv(slfn_path, index=False)

    # 3. GPX4 / seleno / Fe-S / EMT Ewing-excluded sensitivity (Welch 95% CI + HC3 OLS).
    pan_crispr_ids = [str(x).strip() for x in cohorts_crispr.get("subtypes", {}).get("pan_sarcoma", {}).get("model_ids", [])]
    ctrl_crispr_ids = [str(x).strip() for x in cohorts_crispr.get("control_ids", [])]
    all_crispr_ids = sorted(set(pan_crispr_ids) | set(ctrl_crispr_ids))
    if not model_df.empty and all_crispr_ids:
        prolif = (
            compute_proliferation_score(expr_sym, all_crispr_ids, config.statistics.confounders.proliferation_genes)
            if not expr_sym.empty
            else None
        )
        covariates_df = build_model_covariates(model_df, all_crispr_ids, prolif)
    else:
        covariates_df = pd.DataFrame()
    gpx4_df = compute_gpx4_ewing_excluded(
        crispr_matrix,
        cohorts_crispr,
        covariates_df,
        config,
    )
    gpx4_path = results_dir / "sensitivity_gpx4_ewing_excluded.csv"
    gpx4_df.to_csv(gpx4_path, index=False)

    # 4. Osteosarcoma QC-excluded sensitivity.
    fusion_cat_df = _read_optional_csv(results_dir / "fusion_cell_line_catalog.csv")
    osteo_df = compute_osteosarcoma_qc_excluded(
        crispr_matrix,
        cohorts_crispr,
        fusion_cat_df,
    )
    osteo_path = results_dir / "sensitivity_osteosarcoma_qc_excluded.csv"
    osteo_df.to_csv(osteo_path, index=False)

    excluded_os = (
        str(osteo_df["excluded_model_ids"].iloc[0])
        if not osteo_df.empty and "excluded_model_ids" in osteo_df.columns
        else "none"
    )
    audit: dict[str, Any] = {
        "enabled": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "spotlight_drugs": spotlight_drugs,
        "n_overlap_rows": int(len(overlap_df)),
        "n_slfn11_rows": int(len(slfn_df)),
        "n_gpx4_excl_rows": int(len(gpx4_df)),
        "n_osteo_qc_rows": int(len(osteo_df)),
        "osteo_excluded_model_ids": excluded_os,
        "output_files": {
            "overlap": overlap_path.name,
            "slfn11_stratified": slfn_path.name,
            "gpx4_ewing_excluded": gpx4_path.name,
            "osteosarcoma_qc_excluded": osteo_path.name,
        },
    }
    audit_path = proc_dir / "sensitivity_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Sensitivity analyses complete: overlap=%d, slfn11=%d, gpx4_excl=%d, osteo_qc=%d",
        audit["n_overlap_rows"],
        audit["n_slfn11_rows"],
        audit["n_gpx4_excl_rows"],
        audit["n_osteo_qc_rows"],
    )
    return audit
