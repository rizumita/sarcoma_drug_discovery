"""Step 4f (Phase 2): Confounder-adjusted sensitivity analysis via vectorized HC3 OLS."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.analyze_biomarkers import load_omics_gene_matrix
from sarcoma_drug_discovery.analyze_targets import compute_group_statistics
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.preprocess import parse_gene_column

logger = logging.getLogger(__name__)

_CONF_MERGE_COLS = [
    "adj_n_sarcoma",
    "adj_n_control",
    "tech_adj_beta",
    "tech_adj_se",
    "tech_adj_p",
    "tech_adj_fdr",
    "full_adj_beta",
    "full_adj_se",
    "full_adj_p",
    "full_adj_fdr",
    "adherent_n_sarcoma",
    "adherent_mean_diff",
    "adherent_p",
    "confounder_status",
]


def compute_proliferation_score(
    expr_df: pd.DataFrame,
    model_ids: list[str],
    genes: Sequence[str],
) -> pd.Series:
    """Compute per-model proliferation/cell-cycle z-score mean across cohort models."""
    if expr_df.empty or not model_ids or not genes:
        return pd.Series(np.nan, index=model_ids, dtype=float, name="proliferation_score")

    idx_keep = [m for m in model_ids if m in expr_df.index]
    gene_keep = [g.strip().upper() for g in genes if g.strip().upper() in expr_df.columns]
    gene_keep = list(dict.fromkeys(gene_keep))
    if not idx_keep or not gene_keep:
        return pd.Series(np.nan, index=model_ids, dtype=float, name="proliferation_score")

    sub = expr_df.loc[idx_keep, gene_keep].apply(pd.to_numeric, errors="coerce")
    vals = sub.to_numpy(dtype=np.float64)
    with np.errstate(all="ignore"):
        mu = np.nanmean(vals, axis=0)
        sd = np.nanstd(vals, axis=0, ddof=1)
        valid_col = np.isfinite(sd) & (sd > 1e-12)
        if not np.any(valid_col):
            return pd.Series(np.nan, index=model_ids, dtype=float, name="proliferation_score")
        z = (vals[:, valid_col] - mu[valid_col]) / sd[valid_col]
        row_scores = np.nanmean(z, axis=1)

    out = pd.Series(np.nan, index=model_ids, dtype=float, name="proliferation_score")
    out.loc[idx_keep] = row_scores
    return out


def _normalize_growth(val: object) -> str:
    s = "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val).strip().lower()
    if s == "adherent":
        return "Adherent"
    if s in {"mixed", "suspension"}:
        return "Non-Adherent"
    return "Unknown"


def _normalize_age(val: object) -> str:
    s = "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val).strip().lower()
    if s == "adult":
        return "Adult"
    if s in {"pediatric", "fetus"}:
        return "Pediatric"
    return "Unknown"


def _normalize_sex(val: object) -> str:
    s = "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val).strip().lower()
    if s == "male":
        return "Male"
    if s == "female":
        return "Female"
    return "Unknown"


def build_model_covariates(
    model_df: pd.DataFrame,
    model_ids: list[str],
    proliferation_score: pd.Series | None = None,
) -> pd.DataFrame:
    """Build normalized covariate DataFrame indexed by ModelID."""
    m_df = model_df.copy()
    m_df["ModelID"] = m_df["ModelID"].astype(str).str.strip()
    m_df = m_df.drop_duplicates(subset=["ModelID"]).set_index("ModelID")

    cov = pd.DataFrame(index=pd.Index(model_ids, name="ModelID"))
    for src_col, dst_col, fn in (
        ("GrowthPattern", "growth_group", _normalize_growth),
        ("AgeCategory", "age_group", _normalize_age),
        ("Sex", "sex_group", _normalize_sex),
    ):
        if src_col in m_df.columns:
            cov[dst_col] = m_df[src_col].reindex(model_ids).map(fn).to_numpy()
        else:
            cov[dst_col] = "Unknown"

    if proliferation_score is not None:
        cov["proliferation_score"] = pd.to_numeric(
            proliferation_score.reindex(model_ids), errors="coerce"
        ).to_numpy(dtype=np.float64)
    else:
        cov["proliferation_score"] = np.nan
    return cov


def _reduce_full_rank(mat: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Keep linearly independent columns of mat deterministically (always keeps col 0 intercept)."""
    if mat.ndim == 1:
        mat = mat[:, None]
    n, p = mat.shape
    kept: list[np.ndarray] = []
    current = np.empty((n, 0), dtype=np.float64)
    for j in range(p):
        col = mat[:, j]
        if not np.all(np.isfinite(col)):
            continue
        if current.shape[1] == 0:
            if np.linalg.norm(col) > tol:
                kept.append(col)
                current = col[:, None]
            continue
        coef, _, _, _ = np.linalg.lstsq(current, col, rcond=None)
        resid = col - current @ coef
        if float(np.dot(resid, resid)) > tol:
            kept.append(col)
            current = np.column_stack([current, col])
    return current


def fit_ols_hc3_batch(
    Y: np.ndarray,
    x_treat: np.ndarray,
    Z_cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized HC3 heteroscedasticity-robust OLS for treatment effect across m outcomes.

    Model: Y[:, j] = beta_0[j] * x_treat + Z_cov @ gamma[:, j] + eps[:, j].
    Returns (beta_0, se_hc3, p_value), each of shape (m,).
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    n, m = Y_arr.shape
    nan_out = np.full(m, np.nan, dtype=np.float64)
    if n < 4 or m == 0:
        return nan_out.copy(), nan_out.copy(), nan_out.copy()

    x_vec = np.asarray(x_treat, dtype=np.float64).reshape(-1)
    Z_arr = np.asarray(Z_cov, dtype=np.float64)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr[:, None]

    Z_red = _reduce_full_rank(Z_arr)
    if Z_red.shape[1] == 0:
        Z_red = np.ones((n, 1), dtype=np.float64)

    # Verify treatment is not collinear with covariates.
    coef_x, _, _, _ = np.linalg.lstsq(Z_red, x_vec, rcond=None)
    x_res = x_vec - Z_red @ coef_x
    if float(np.dot(x_res, x_res)) <= 1e-10:
        return nan_out.copy(), nan_out.copy(), nan_out.copy()

    X = np.column_stack([x_vec, Z_red])
    k = X.shape[1]
    df = n - k
    if df <= 1:
        return nan_out.copy(), nan_out.copy(), nan_out.copy()

    Q, R = np.linalg.qr(X, mode="reduced")
    A = np.linalg.solve(R, Q.T)  # (k, n), satisfies A @ Y = beta_hat
    B = A @ Y_arr  # (k, m)
    E = Y_arr - X @ B  # (n, m)
    h = np.sum(Q**2, axis=1)
    denom = np.maximum(1.0 - h, 1e-4)

    beta = B[0, :].copy()
    a0_scaled = A[0, :] / denom
    var_hc3 = (a0_scaled**2) @ (E**2)
    se = np.sqrt(np.maximum(var_hc3, 0.0))

    p_val = np.full(m, 1.0, dtype=np.float64)
    valid_se = np.isfinite(se) & (se > 1e-15)
    t_stat = np.zeros(m, dtype=np.float64)
    t_stat[valid_se] = beta[valid_se] / se[valid_se]
    p_val[valid_se] = 2.0 * stats.t.sf(np.abs(t_stat[valid_se]), df)

    zero_se_nonzero_b = (~valid_se) & np.isfinite(beta) & (np.abs(beta) > 1e-12)
    p_val[zero_se_nonzero_b] = 0.0
    p_val = np.where(np.isfinite(p_val), np.clip(p_val, 0.0, 1.0), 1.0)
    return beta, se, p_val


def _build_design_covariates(
    cov_df: pd.DataFrame,
    *,
    cat_cols: Sequence[str],
    use_proliferation: bool,
) -> np.ndarray:
    n = len(cov_df)
    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    for col in cat_cols:
        vals = cov_df[col].astype(str).to_numpy()
        uniq = sorted(set(vals.tolist()))
        if len(uniq) <= 1:
            continue
        # Drop first level as reference category (prefer Adherent / Adult / Male when present).
        ref = uniq[0]
        for preferred in ("Adherent", "Adult", "Male"):
            if preferred in uniq:
                ref = preferred
                break
        for lvl in uniq:
            if lvl == ref:
                continue
            cols.append((vals == lvl).astype(np.float64))
    if use_proliferation and "proliferation_score" in cov_df.columns:
        cols.append(cov_df["proliferation_score"].to_numpy(dtype=np.float64))
    return np.column_stack(cols)


def compute_confounder_stats_for_matrix(
    matrix: pd.DataFrame,
    sarcoma_ids: list[str],
    control_ids: list[str],
    covariates_df: pd.DataFrame,
    config: PipelineConfig,
    *,
    use_proliferation: bool,
) -> pd.DataFrame:
    """Run batch HC3 OLS (tech_adj & full_adj) and adherent-only Welch t-test per feature."""
    out_cols = ["feature", *_CONF_MERGE_COLS[:-1]]  # excludes confounder_status assigned at enrich
    if matrix.empty or not sarcoma_ids or not control_ids:
        return pd.DataFrame(columns=out_cols)

    c_cfg = config.statistics.confounders
    s_set = set(sarcoma_ids)
    c_set = set(control_ids)
    ordered_ids = [m for m in (sarcoma_ids + control_ids) if m in matrix.index and m in covariates_df.index]
    if not ordered_ids:
        return pd.DataFrame(columns=out_cols)

    cov_sub = covariates_df.loc[ordered_ids].copy()
    if use_proliferation:
        valid_cov_mask = np.isfinite(cov_sub["proliferation_score"].to_numpy(dtype=np.float64))
        ordered_ids = [m for m, ok in zip(ordered_ids, valid_cov_mask) if ok]
        cov_sub = cov_sub.loc[ordered_ids]

    n_s_total = sum(1 for m in ordered_ids if m in s_set)
    n_c_total = sum(1 for m in ordered_ids if m in c_set)
    if n_s_total < c_cfg.min_samples_sarcoma or n_c_total < c_cfg.min_samples_control:
        return pd.DataFrame(columns=out_cols)

    x_full = np.array([1.0 if m in s_set else 0.0 for m in ordered_ids], dtype=np.float64)
    Y_full = matrix.loc[ordered_ids].to_numpy(dtype=np.float64, copy=False)
    features = np.asarray(matrix.columns.astype(str))
    m_total = len(features)

    adj_n_s = np.zeros(m_total, dtype=int)
    adj_n_c = np.zeros(m_total, dtype=int)
    tech_beta = np.full(m_total, np.nan, dtype=np.float64)
    tech_se = np.full(m_total, np.nan, dtype=np.float64)
    tech_p = np.full(m_total, np.nan, dtype=np.float64)
    full_beta = np.full(m_total, np.nan, dtype=np.float64)
    full_se = np.full(m_total, np.nan, dtype=np.float64)
    full_p = np.full(m_total, np.nan, dtype=np.float64)

    # Group columns by identical finite-row mask for blazing-fast vectorized HC3 OLS.
    finite_mat = np.isfinite(Y_full)
    mask_groups: dict[bytes, list[int]] = {}
    for j in range(m_total):
        key = finite_mat[:, j].tobytes()
        mask_groups.setdefault(key, []).append(j)

    for mask_bytes, col_indices in mask_groups.items():
        row_mask = np.frombuffer(mask_bytes, dtype=bool)
        x_grp = x_full[row_mask]
        ns = int(np.sum(x_grp == 1.0))
        nc = int(np.sum(x_grp == 0.0))
        idx_arr = np.asarray(col_indices, dtype=int)
        adj_n_s[idx_arr] = ns
        adj_n_c[idx_arr] = nc
        if ns < c_cfg.min_samples_sarcoma or nc < c_cfg.min_samples_control:
            continue

        Y_grp = Y_full[np.ix_(row_mask, idx_arr)]
        cov_grp = cov_sub.iloc[row_mask]

        Z_tech = _build_design_covariates(
            cov_grp, cat_cols=("growth_group",), use_proliferation=use_proliferation
        )
        tb, ts, tp = fit_ols_hc3_batch(Y_grp, x_grp, Z_tech)
        tech_beta[idx_arr] = tb
        tech_se[idx_arr] = ts
        tech_p[idx_arr] = tp

        Z_full = _build_design_covariates(
            cov_grp,
            cat_cols=("growth_group", "age_group", "sex_group"),
            use_proliferation=use_proliferation,
        )
        fb, fs, fp = fit_ols_hc3_batch(Y_grp, x_grp, Z_full)
        full_beta[idx_arr] = fb
        full_se[idx_arr] = fs
        full_p[idx_arr] = fp

    tech_fdr = np.full(m_total, np.nan, dtype=np.float64)
    t_fin = np.isfinite(tech_p)
    if np.any(t_fin):
        _, q_t, _, _ = multipletests(tech_p[t_fin], method=config.statistics.fdr_method)
        tech_fdr[t_fin] = q_t

    full_fdr = np.full(m_total, np.nan, dtype=np.float64)
    f_fin = np.isfinite(full_p)
    if np.any(f_fin):
        _, q_f, _, _ = multipletests(full_p[f_fin], method=config.statistics.fdr_method)
        full_fdr[f_fin] = q_f

    # Adherent-only sensitivity check (Welch t-test).
    adh_ids_s = [m for m in sarcoma_ids if m in covariates_df.index and covariates_df.at[m, "growth_group"] == "Adherent" and m in matrix.index]
    adh_ids_c = [m for m in control_ids if m in covariates_df.index and covariates_df.at[m, "growth_group"] == "Adherent" and m in matrix.index]
    adh_n_s = np.full(m_total, 0, dtype=int)
    adh_diff = np.full(m_total, np.nan, dtype=np.float64)
    adh_p = np.full(m_total, np.nan, dtype=np.float64)
    if len(adh_ids_s) >= c_cfg.min_adherent_sarcoma and len(adh_ids_c) >= c_cfg.min_samples_control:
        adh_df = compute_group_statistics(
            matrix,
            adh_ids_s,
            adh_ids_c,
            min_samples_sarcoma=c_cfg.min_adherent_sarcoma,
            min_samples_control=c_cfg.min_samples_control,
            fdr_method=config.statistics.fdr_method,
        )
        if not adh_df.empty:
            feat_to_i = {str(f): i for i, f in enumerate(features)}
            for _, r in adh_df.iterrows():
                ii = feat_to_i.get(str(r["feature"]))
                if ii is not None:
                    adh_n_s[ii] = int(r["n_sarcoma"])
                    adh_diff[ii] = float(r["mean_diff"])
                    adh_p[ii] = float(r["p_value"])

    return pd.DataFrame(
        {
            "feature": features,
            "adj_n_sarcoma": adj_n_s,
            "adj_n_control": adj_n_c,
            "tech_adj_beta": tech_beta,
            "tech_adj_se": tech_se,
            "tech_adj_p": tech_p,
            "tech_adj_fdr": tech_fdr,
            "full_adj_beta": full_beta,
            "full_adj_se": full_se,
            "full_adj_p": full_p,
            "full_adj_fdr": full_fdr,
            "adherent_n_sarcoma": adh_n_s,
            "adherent_mean_diff": adh_diff,
            "adherent_p": adh_p,
        }
    )


def enrich_results_with_confounders(
    result_df: pd.DataFrame,
    conf_stats_df: pd.DataFrame,
    *,
    key_col: str,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Left-join confounder-adjusted stats and classify robustness (idempotent)."""
    clean_df = result_df.drop(
        columns=[c for c in _CONF_MERGE_COLS if c in result_df.columns], errors="ignore"
    ).copy()
    if clean_df.empty or conf_stats_df.empty:
        for col in _CONF_MERGE_COLS:
            clean_df[col] = "Not Evaluated" if col == "confounder_status" else np.nan
        return clean_df

    join_df = conf_stats_df.rename(columns={"feature": key_col})
    merged = clean_df.merge(join_df, on=key_col, how="left")

    robust_p = config.statistics.confounders.robust_p_threshold
    fdr_thresh = config.statistics.fdr_threshold
    has_unadj_p = "p_value" in merged.columns
    statuses: list[str] = []
    for _, r in merged.iterrows():
        md = pd.to_numeric(r.get("mean_diff"), errors="coerce")
        unadj_p = pd.to_numeric(r.get("p_value"), errors="coerce") if has_unadj_p else np.nan
        tb = pd.to_numeric(r.get("tech_adj_beta"), errors="coerce")
        tp = pd.to_numeric(r.get("tech_adj_p"), errors="coerce")
        fb = pd.to_numeric(r.get("full_adj_beta"), errors="coerce")
        fp = pd.to_numeric(r.get("full_adj_p"), errors="coerce")
        ffdr = pd.to_numeric(r.get("full_adj_fdr"), errors="coerce")

        if not (np.isfinite(md) and md < 0.0 and np.isfinite(tp) and np.isfinite(tb)):
            statuses.append("Not Evaluated")
        elif has_unadj_p and np.isfinite(unadj_p) and unadj_p >= robust_p:
            statuses.append("Not Significant (Unadjusted)")
        elif tb < 0.0 and tp < robust_p:
            if np.isfinite(fb) and np.isfinite(fp) and fb < 0.0 and fp < robust_p:
                if np.isfinite(ffdr) and ffdr < fdr_thresh:
                    statuses.append("Robust (Full-Adj FDR)")
                else:
                    statuses.append("Robust (Full-Adj Nominal)")
            else:
                statuses.append("Tech-Robust / Age-Shared")
        else:
            statuses.append("Confounded (Growth/Prolif)")

    merged["confounder_status"] = statuses
    return merged


def _summarize_covariates(cov_df: pd.DataFrame, ids: list[str]) -> dict[str, Any]:
    sub = cov_df.reindex([m for m in ids if m in cov_df.index])
    if sub.empty:
        return {
            "n": 0,
            "n_with_prolif": 0,
            "prolif_mean": None,
            "prolif_sd": None,
            "pct_pediatric": None,
            "pct_non_adherent": None,
        }
    ps = pd.to_numeric(sub["proliferation_score"], errors="coerce").dropna()
    return {
        "n": int(len(sub)),
        "n_with_prolif": int(len(ps)),
        "prolif_mean": float(ps.mean()) if not ps.empty else None,
        "prolif_sd": float(ps.std(ddof=1)) if len(ps) > 1 else None,
        "pct_pediatric": float((sub["age_group"] == "Pediatric").mean() * 100.0),
        "pct_non_adherent": float((sub["growth_group"] == "Non-Adherent").mean() * 100.0),
    }


def _count_statuses(df: pd.DataFrame) -> dict[str, int]:
    if df.empty or "confounder_status" not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df["confounder_status"].value_counts().to_dict().items()}


def run_analyze_confounders(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Run Step 4f confounder-adjusted sensitivity analysis across CRISPR and PRISM."""
    c_cfg = config.statistics.confounders
    if not c_cfg.enabled:
        logger.info("Confounder analysis disabled in config; skipping step 'confounders'.")
        return {}

    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    summary_path = proc_dir / "preprocess_summary.json"
    model_path = raw_dir / str(config.data.files.model.filename)
    if not summary_path.exists() or not model_path.exists():
        logger.info("Required preprocess/model files missing; skipping step 'confounders'.")
        return {}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_df = pd.read_csv(model_path, low_memory=False)
    common_essentials = {g.strip().upper() for g in summary.get("common_essentials", [])}

    # Optional proliferation score from expression matrix (loads only 20 genes).
    expr_df: pd.DataFrame | None = None
    expr_fname = config.data.files.omics_expression.filename
    if expr_fname:
        expr_path = raw_dir / expr_fname
        if expr_path.exists():
            expr_df = load_omics_gene_matrix(expr_path, genes=set(c_cfg.proliferation_genes))
            logger.info(
                "Loaded %d/%d proliferation genes from %s",
                len(expr_df.columns),
                len(c_cfg.proliferation_genes),
                expr_fname,
            )

    use_prolif = expr_df is not None and not expr_df.empty
    balance_audit: dict[str, dict[str, Any]] = {}
    targets_audit: dict[str, dict[str, Any]] = {}
    drugs_audit: dict[str, dict[str, Any]] = {}

    # 1. CRISPR subtypes
    crispr_path = proc_dir / "crispr_matrix.csv"
    if crispr_path.exists():
        crispr_mat = pd.read_csv(crispr_path, index_col=0)
        crispr_mat.index = crispr_mat.index.astype(str).str.strip()
        keep_cols = [c for c in crispr_mat.columns if parse_gene_column(c)[0] not in common_essentials]
        crispr_mat = crispr_mat[keep_cols]

        c_cohort = summary["cohorts"]["crispr"]
        ctrl_ids = list(c_cohort["control_ids"])
        all_c_ids = sorted(set(ctrl_ids) | {m for info in c_cohort["subtypes"].values() for m in info["model_ids"]})
        prolif_c = compute_proliferation_score(expr_df, all_c_ids, c_cfg.proliferation_genes) if use_prolif and expr_df is not None else None
        cov_c = build_model_covariates(model_df, all_c_ids, prolif_c)
        balance_audit["crispr"] = {"control": _summarize_covariates(cov_c, ctrl_ids)}

        for slug, info in c_cohort["subtypes"].items():
            s_ids = list(info["model_ids"])
            if slug in {"pan_sarcoma", "ewing_sarcoma"}:
                balance_audit["crispr"][slug] = _summarize_covariates(cov_c, s_ids)
            t_path = results_dir / f"target_genes_{slug}.csv"
            if not t_path.exists():
                continue
            conf_df = compute_confounder_stats_for_matrix(
                crispr_mat, s_ids, ctrl_ids, cov_c, config, use_proliferation=use_prolif
            )
            t_df = pd.read_csv(t_path, low_memory=False)
            enriched = enrich_results_with_confounders(t_df, conf_df, key_col="feature", config=config)
            enriched.to_csv(t_path, index=False)
            pri = enriched[enriched["is_priority_target"].fillna(False).astype(bool)]
            targets_audit[slug] = {
                "n_priority_total": int(len(pri)),
                "priority_status_counts": _count_statuses(pri),
            }
            logger.info("Confounders CRISPR [%s]: priority=%s", slug, targets_audit[slug]["priority_status_counts"])

    # 2. PRISM subtypes
    prism_path = proc_dir / "prism_matrix.csv"
    if prism_path.exists():
        prism_mat = pd.read_csv(prism_path, index_col=0)
        prism_mat.index = prism_mat.index.astype(str).str.strip()

        p_cohort = summary["cohorts"]["prism"]
        ctrl_ids = list(p_cohort["control_ids"])
        all_p_ids = sorted(set(ctrl_ids) | {m for info in p_cohort["subtypes"].values() for m in info["model_ids"]})
        prolif_p = compute_proliferation_score(expr_df, all_p_ids, c_cfg.proliferation_genes) if use_prolif and expr_df is not None else None
        cov_p = build_model_covariates(model_df, all_p_ids, prolif_p)
        balance_audit["prism"] = {"control": _summarize_covariates(cov_p, ctrl_ids)}

        for slug, info in p_cohort["subtypes"].items():
            s_ids = list(info["model_ids"])
            if slug in {"pan_sarcoma", "ewing_sarcoma"}:
                balance_audit["prism"][slug] = _summarize_covariates(cov_p, s_ids)
            all_path = results_dir / f"drug_candidates_all_{slug}.csv"
            if not all_path.exists():
                continue
            conf_df = compute_confounder_stats_for_matrix(
                prism_mat, s_ids, ctrl_ids, cov_p, config, use_proliferation=use_prolif
            )
            all_df = pd.read_csv(all_path, low_memory=False)
            all_enriched = enrich_results_with_confounders(all_df, conf_df, key_col="compound_key", config=config)
            all_enriched.to_csv(all_path, index=False)

            app_path = results_dir / f"drug_candidates_approved_{slug}.csv"
            app_counts: dict[str, int] = {}
            app_total = 0
            if app_path.exists():
                app_df = pd.read_csv(app_path, low_memory=False)
                app_enriched = enrich_results_with_confounders(app_df, conf_df, key_col="compound_key", config=config)
                app_enriched.to_csv(app_path, index=False)
                app_total = int(len(app_enriched))
                app_counts = _count_statuses(app_enriched)
            drugs_audit[slug] = {
                "n_approved_total": app_total,
                "approved_status_counts": app_counts,
            }
            logger.info("Confounders PRISM [%s]: approved=%s", slug, app_counts)

    audit_payload: dict[str, Any] = {
        "enabled": True,
        "use_proliferation_score": use_prolif,
        "n_proliferation_genes_used": int(len(expr_df.columns)) if use_prolif and expr_df is not None else 0,
        "robust_p_threshold": c_cfg.robust_p_threshold,
        "covariate_balance": balance_audit,
        "targets": targets_audit,
        "drugs": drugs_audit,
    }
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "confounder_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit_payload
