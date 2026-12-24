"""Step 3: Vectorized CRISPR target gene discovery and shared statistics engine."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.preprocess import parse_gene_column

logger = logging.getLogger(__name__)


def compute_group_statistics(
    matrix: pd.DataFrame,
    sarcoma_ids: list[str],
    control_ids: list[str],
    *,
    min_samples_sarcoma: int,
    min_samples_control: int,
    fdr_method: str = "fdr_bh",
) -> pd.DataFrame:
    """Compare sarcoma vs control across all columns using vectorized Welch t-test.

    Sign convention: mean_diff = mean(sarcoma) - mean(control).
    Negative values indicate higher lethality/sensitivity in sarcoma.

    Features failing pairwise-complete minimum counts are excluded BEFORE FDR correction.
    """
    result_cols = [
        "feature",
        "n_sarcoma",
        "n_control",
        "sarcoma_mean",
        "control_mean",
        "sarcoma_median",
        "control_median",
        "mean_diff",
        "median_diff",
        "cohens_d",
        "t_stat",
        "p_value",
        "fdr",
        "mwu_p",
        "mwu_fdr",
    ]
    if matrix.empty or not sarcoma_ids or not control_ids:
        return pd.DataFrame(columns=result_cols)

    s_ids = [i for i in sarcoma_ids if i in matrix.index]
    c_ids = [i for i in control_ids if i in matrix.index]
    if len(s_ids) < min_samples_sarcoma or len(c_ids) < min_samples_control:
        return pd.DataFrame(columns=result_cols)

    s_vals = matrix.loc[s_ids].to_numpy(dtype=np.float64, copy=False)
    c_vals = matrix.loc[c_ids].to_numpy(dtype=np.float64, copy=False)
    features = np.asarray(matrix.columns.astype(str))

    n_s = np.sum(np.isfinite(s_vals), axis=0)
    n_c = np.sum(np.isfinite(c_vals), axis=0)

    valid_mask = (n_s >= min_samples_sarcoma) & (n_c >= min_samples_control)
    if not np.any(valid_mask):
        return pd.DataFrame(columns=result_cols)

    s_vals = s_vals[:, valid_mask]
    c_vals = c_vals[:, valid_mask]
    n_s = n_s[valid_mask]
    n_c = n_c[valid_mask]
    features = features[valid_mask]

    with np.errstate(all="ignore"):
        s_mean = np.nanmean(s_vals, axis=0)
        c_mean = np.nanmean(c_vals, axis=0)
        s_median = np.nanmedian(s_vals, axis=0)
        c_median = np.nanmedian(c_vals, axis=0)
        s_var = np.nanvar(s_vals, axis=0, ddof=1)
        c_var = np.nanvar(c_vals, axis=0, ddof=1)

        mean_diff = s_mean - c_mean
        median_diff = s_median - c_median

        # Welch-type Cohen's d for unequal sample sizes.
        pooled_sd = np.sqrt((s_var + c_var) / 2.0)
        cohens_d = np.where(
            np.isfinite(pooled_sd) & (pooled_sd > 0.0),
            mean_diff / pooled_sd,
            np.nan,
        )

        se_sq = (s_var / n_s) + (c_var / n_c)
        se = np.sqrt(se_sq)

        # Welch-Satterthwaite degrees of freedom.
        df_num = se_sq**2
        df_den = ((s_var / n_s) ** 2) / (n_s - 1) + ((c_var / n_c) ** 2) / (n_c - 1)
        df_welch = np.where(df_den > 0.0, df_num / df_den, np.nan)

        t_stat = np.full(features.shape[0], np.nan, dtype=np.float64)
        p_vals = np.full(features.shape[0], 1.0, dtype=np.float64)

        nonzero_se = np.isfinite(se) & (se > 0.0) & np.isfinite(df_welch) & (df_welch > 0.0)
        t_stat[nonzero_se] = mean_diff[nonzero_se] / se[nonzero_se]
        p_vals[nonzero_se] = 2.0 * stats.t.sf(np.abs(t_stat[nonzero_se]), df_welch[nonzero_se])

        # Constant within both groups but different means: exact deterministic separation.
        zero_se_diff = (~nonzero_se) & np.isfinite(mean_diff) & (mean_diff != 0.0)
        t_stat[zero_se_diff] = np.sign(mean_diff[zero_se_diff]) * np.inf
        p_vals[zero_se_diff] = 0.0

        # Constant and identical means (variance 0 in both groups).
        zero_se_same = (~nonzero_se) & np.isfinite(mean_diff) & (mean_diff == 0.0)
        t_stat[zero_se_same] = 0.0
        p_vals[zero_se_same] = 1.0

    # Clip invalid p-values just in case of numerical edge cases.
    p_vals = np.where(np.isfinite(p_vals), np.clip(p_vals, 0.0, 1.0), 1.0)
    _, fdr_vals, _, _ = multipletests(p_vals, method=fdr_method)

    # Secondary nonparametric check: Mann-Whitney U test (safe on degenerate columns).
    n_feat = features.shape[0]
    mwu_p = np.ones(n_feat, dtype=np.float64)
    for i in range(n_feat):
        x = s_vals[:, i]
        y = c_vals[:, i]
        x = x[np.isfinite(x)]
        y = y[np.isfinite(y)]
        if x.size == 0 or y.size == 0:
            mwu_p[i] = 1.0
            continue
        if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
            mwu_p[i] = 1.0
            continue
        try:
            _, pv = stats.mannwhitneyu(x, y, alternative="two-sided")
            mwu_p[i] = float(pv) if np.isfinite(pv) else 1.0
        except ValueError:
            mwu_p[i] = 1.0

    _, mwu_fdr, _, _ = multipletests(mwu_p, method=fdr_method)

    return pd.DataFrame(
        {
            "feature": features,
            "n_sarcoma": n_s.astype(int),
            "n_control": n_c.astype(int),
            "sarcoma_mean": s_mean,
            "control_mean": c_mean,
            "sarcoma_median": s_median,
            "control_median": c_median,
            "mean_diff": mean_diff,
            "median_diff": median_diff,
            "cohens_d": cohens_d,
            "t_stat": t_stat,
            "p_value": p_vals,
            "fdr": fdr_vals,
            "mwu_p": mwu_p,
            "mwu_fdr": mwu_fdr,
        }
    )


def analyze_targets_for_subtype(
    crispr_matrix: pd.DataFrame,
    sarcoma_ids: list[str],
    control_ids: list[str],
    common_essentials: set[str],
    config: PipelineConfig,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run CRISPR vulnerability analysis for one subtype, excluding common essentials pre-FDR."""
    col_symbols: list[str] = []
    col_entrez: list[str | None] = []
    keep_cols: list[str] = []
    excluded_essentials = 0

    essentials_upper = {g.strip().upper() for g in common_essentials}
    for col in crispr_matrix.columns:
        symbol, entrez = parse_gene_column(col)
        if symbol in essentials_upper:
            excluded_essentials += 1
            continue
        keep_cols.append(col)
        col_symbols.append(symbol)
        col_entrez.append(entrez)

    filtered_matrix = crispr_matrix[keep_cols]
    col_to_meta = {
        col: (sym, ent) for col, sym, ent in zip(keep_cols, col_symbols, col_entrez)
    }

    stats_df = compute_group_statistics(
        filtered_matrix,
        sarcoma_ids,
        control_ids,
        min_samples_sarcoma=config.cohort.min_samples_sarcoma,
        min_samples_control=config.cohort.min_samples_control,
        fdr_method=config.statistics.fdr_method,
    )

    if stats_df.empty:
        empty_cols = [
            "gene_symbol",
            "entrez_id",
            "feature",
            "n_sarcoma",
            "n_control",
            "sarcoma_mean",
            "control_mean",
            "sarcoma_median",
            "control_median",
            "mean_diff",
            "median_diff",
            "cohens_d",
            "t_stat",
            "p_value",
            "fdr",
            "mwu_p",
            "mwu_fdr",
            "n_dependent",
            "fraction_dependent",
            "is_priority_target",
        ]
        return pd.DataFrame(columns=empty_cols), {
            "n_common_essentials_excluded": excluded_essentials,
            "n_genes_tested": 0,
            "n_priority_targets": 0,
        }

    stats_df["gene_symbol"] = stats_df["feature"].map(lambda c: col_to_meta[c][0])
    stats_df["entrez_id"] = stats_df["feature"].map(lambda c: col_to_meta[c][1] or "")

    # Compute dependency count/fraction within sarcoma lines.
    s_ids = [i for i in sarcoma_ids if i in filtered_matrix.index]
    s_sub = filtered_matrix.loc[s_ids, stats_df["feature"].tolist()]
    dep_thresh = config.statistics.crispr.dependent_score_threshold
    n_dep = (s_sub.to_numpy(dtype=np.float64) < dep_thresh).sum(axis=0).astype(int)
    stats_df["n_dependent"] = n_dep
    stats_df["fraction_dependent"] = np.where(
        stats_df["n_sarcoma"] > 0,
        stats_df["n_dependent"] / stats_df["n_sarcoma"],
        0.0,
    )

    c_cfg = config.statistics.crispr
    stats_df["is_priority_target"] = (
        (stats_df["fdr"] < config.statistics.fdr_threshold)
        & (stats_df["mean_diff"] <= c_cfg.mean_diff_max)
        & (stats_df["sarcoma_mean"] < c_cfg.sarcoma_mean_max)
        & (stats_df["control_mean"] >= c_cfg.control_mean_min)
        & (stats_df["median_diff"] < 0.0)
        & (stats_df["n_dependent"] >= c_cfg.min_dependent_lines)
    )

    # Deterministic sort: priority first, then sarcoma-vulnerable (mean_diff < 0),
    # then FDR asc, mean_diff asc, gene_symbol asc.
    stats_df["_is_sarcoma_vuln"] = stats_df["mean_diff"] < 0.0
    stats_df = (
        stats_df.sort_values(
            by=["is_priority_target", "_is_sarcoma_vuln", "fdr", "mean_diff", "gene_symbol"],
            ascending=[False, False, True, True, True],
        )
        .drop(columns=["_is_sarcoma_vuln"])
        .reset_index(drop=True)
    )

    ordered_cols = [
        "gene_symbol",
        "entrez_id",
        "feature",
        "n_sarcoma",
        "n_control",
        "sarcoma_mean",
        "control_mean",
        "sarcoma_median",
        "control_median",
        "mean_diff",
        "median_diff",
        "cohens_d",
        "t_stat",
        "p_value",
        "fdr",
        "mwu_p",
        "mwu_fdr",
        "n_dependent",
        "fraction_dependent",
        "is_priority_target",
    ]
    stats_df = stats_df[ordered_cols]

    meta = {
        "n_common_essentials_excluded": excluded_essentials,
        "n_genes_tested": int(len(stats_df)),
        "n_priority_targets": int(stats_df["is_priority_target"].sum()),
    }
    return stats_df, meta


def run_analyze_targets(config: PipelineConfig, base_dir: Path) -> dict[str, dict[str, int]]:
    """Run Step 3 target discovery for all valid CRISPR sarcoma subtypes."""
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((proc_dir / "preprocess_summary.json").read_text(encoding="utf-8"))
    crispr_matrix = pd.read_csv(proc_dir / "crispr_matrix.csv", index_col=0)
    crispr_matrix.index = crispr_matrix.index.astype(str)
    common_essentials = set(summary.get("common_essentials", []))

    crispr_cohort = summary["cohorts"]["crispr"]
    control_ids = crispr_cohort["control_ids"]
    subtypes = crispr_cohort["subtypes"]

    audit: dict[str, dict[str, int]] = {}
    for slug, info in subtypes.items():
        df, meta = analyze_targets_for_subtype(
            crispr_matrix,
            info["model_ids"],
            control_ids,
            common_essentials,
            config,
        )
        out_path = results_dir / f"target_genes_{slug}.csv"
        df.to_csv(out_path, index=False)
        audit[slug] = meta
        logger.info(
            "Targets [%s]: tested=%d, essentials_excluded=%d, priority=%d -> %s",
            slug,
            meta["n_genes_tested"],
            meta["n_common_essentials_excluded"],
            meta["n_priority_targets"],
            out_path.name,
        )
    (proc_dir / "target_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit
