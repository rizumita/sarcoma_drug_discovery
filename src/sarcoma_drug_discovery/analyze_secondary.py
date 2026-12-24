"""Step 4c (Phase 2): PRISM Secondary Screen (8-point dose-response AUC / IC50) integration."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import (
    _build_subtype_groups,
    canonicalize_match_name,
    extract_broad_core_id,
    normalize_drug_name,
)

logger = logging.getLogger(__name__)

_SEC_REQUIRED_COLS = [
    "broad_id",
    "depmap_id",
    "screen_id",
    "lower_limit",
    "r2",
    "auc",
    "ic50",
    "name",
]

_SEC_MERGE_COLS = [
    "sec_n_sarcoma",
    "sec_n_control",
    "sec_screens_used",
    "sec_auc_sarcoma_mean",
    "sec_auc_control_mean",
    "sec_auc_sarcoma_median",
    "sec_auc_control_median",
    "sec_auc_diff",
    "sec_auc_p_value",
    "sec_auc_mwu_p",
    "sec_auc_fdr",
    "sec_ic50_sarcoma_median_uM",
    "sec_ic50_control_median_uM",
    "sec_ic50_fold_selectivity",
    "sec_n_sarcoma_ic50_reached",
    "sec_frac_sub_uM",
    "sec_sarcoma_median_r2",
    "sec_potency_tier",
    "sec_validated",
    "sec_fdr_validated",
]


def _classify_potency_tier(ic50_median_uM: float, max_dose_uM: float) -> str:
    if not np.isfinite(ic50_median_uM) or ic50_median_uM >= max_dose_uM:
        return f"Inactive (>{max_dose_uM:g} uM)"
    if ic50_median_uM < 0.1:
        return "High (<0.1 uM)"
    if ic50_median_uM < 1.0:
        return "Moderate (0.1-1 uM)"
    return f"Low (1-{max_dose_uM:g} uM)"


def _merge_screens(series: pd.Series) -> str:
    vals = sorted({str(v).strip() for v in series.dropna() if str(v).strip()})
    return "+".join(vals)


def load_secondary_dose_response(path: Path, config: PipelineConfig) -> pd.DataFrame:
    """Load, QC-filter, clip AUC, left/right-censor IC50, and MTS010-prioritize curves."""
    sec_cfg = config.statistics.secondary
    header = pd.read_csv(path, nrows=0).columns.tolist()
    usecols = [c for c in [*_SEC_REQUIRED_COLS, "slope", "passed_str_profiling"] if c in header]

    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "canon_name",
                "drug_name_norm",
                "broad_core_id",
                "drug_name",
                "depmap_id",
                "screen_id",
                "auc",
                "ic50_censored_uM",
                "is_ic50_reached",
                "r2",
            ]
        )

    # Filter failed STR profiling if requested and present.
    if sec_cfg.exclude_failed_str_profiling and "passed_str_profiling" in df.columns:
        str_col = df["passed_str_profiling"]
        if str_col.dtype == object:
            passed_mask = ~str_col.fillna("").astype(str).str.strip().str.lower().isin(
                {"false", "0", "f", "no"}
            )
        else:
            passed_mask = str_col.fillna(True).astype(bool)
        df = df[passed_mask].copy()

    df["depmap_id"] = df["depmap_id"].fillna("").astype(str).str.strip()
    df["broad_id"] = df["broad_id"].fillna("").astype(str).str.strip()
    df["screen_id"] = df["screen_id"].fillna("").astype(str).str.strip()
    df["name"] = df["name"].fillna("").astype(str).str.strip()
    df = df[(df["depmap_id"] != "") & ((df["name"] != "") | (df["broad_id"] != ""))].copy()

    for col in ("lower_limit", "r2", "auc", "ic50", "slope"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    # Clip extreme AUC outliers (> max_auc_clip) to prevent skewing Welch t-tests.
    auc_clipped_count = int((df["auc"] > sec_cfg.max_auc_clip).sum())
    df["auc"] = df["auc"].clip(lower=0.0, upper=sec_cfg.max_auc_clip)

    df["drug_name_norm"] = df["name"].map(normalize_drug_name)
    df["canon_name"] = df["name"].map(canonicalize_match_name)
    df["broad_core_id"] = df["broad_id"].map(extract_broad_core_id)
    empty_canon = df["canon_name"] == ""
    if empty_canon.any():
        df.loc[empty_canon, "canon_name"] = df.loc[empty_canon, "broad_core_id"].where(
            df.loc[empty_canon, "broad_core_id"] != "", df.loc[empty_canon, "broad_id"]
        )

    # Left- and right-censor IC50 within [min_dose_uM, max_dose_uM].
    # Guard against inverted 4PL fits (slope <= 0) whose upward crossings emit spurious low IC50s.
    min_d = float(sec_cfg.min_dose_uM)
    max_d = float(sec_cfg.max_dose_uM)
    ic50_raw = df["ic50"].to_numpy(dtype=np.float64, copy=False)
    lower_lim = df["lower_limit"].to_numpy(dtype=np.float64, copy=False)
    auc_vals = df["auc"].to_numpy(dtype=np.float64, copy=False)
    slope_vals = df["slope"].to_numpy(dtype=np.float64, copy=False)

    inverted_slope = np.isfinite(slope_vals) & (slope_vals <= 0.0)
    n_inverted_censored = int(np.sum(inverted_slope & np.isfinite(ic50_raw)))
    if n_inverted_censored > 0:
        logger.info(
            "Secondary QC: censored %d inverted 4PL curves (slope <= 0) with finite IC50 as unreached (>%g uM).",
            n_inverted_censored,
            max_d,
        )

    below_min = (~inverted_slope) & np.isfinite(ic50_raw) & (ic50_raw > 0.0) & (ic50_raw < min_d)
    in_range = (~inverted_slope) & np.isfinite(ic50_raw) & (ic50_raw >= min_d) & (ic50_raw <= max_d)
    over_max = (~inverted_slope) & np.isfinite(ic50_raw) & (ic50_raw > max_d)
    resistant_na = (~np.isfinite(ic50_raw)) & (
        (np.isfinite(lower_lim) & (lower_lim >= 0.5))
        | (np.isfinite(auc_vals) & (auc_vals >= 0.5))
    )

    ic50_censored = np.full(len(df), np.nan, dtype=np.float64)
    ic50_censored[below_min] = min_d
    ic50_censored[in_range] = ic50_raw[in_range]
    ic50_censored[over_max | resistant_na | inverted_slope] = max_d

    df["ic50_censored_uM"] = ic50_censored
    df["is_ic50_reached"] = below_min | in_range

    # Prefer technical redo screen (default: MTS010) per compound x cell line.
    prefer_id = sec_cfg.prefer_screen_id.strip().upper()
    df["_is_preferred"] = df["screen_id"].str.upper() == prefer_id
    has_pref = df.groupby(["canon_name", "depmap_id"])["_is_preferred"].transform("any")
    df = df[(~has_pref) | df["_is_preferred"]].copy()

    # Collapse any remaining replicates per (canon_name, depmap_id) via median.
    collapsed = (
        df.groupby(["canon_name", "depmap_id"], as_index=False, sort=False)
        .agg(
            drug_name_norm=("drug_name_norm", "first"),
            broad_core_id=("broad_core_id", "first"),
            drug_name=("name", "first"),
            screen_id=("screen_id", _merge_screens),
            auc=("auc", "median"),
            ic50_censored_uM=("ic50_censored_uM", "median"),
            is_ic50_reached=("is_ic50_reached", "any"),
            r2=("r2", "median"),
        )
    )
    logger.info(
        "Loaded PRISM Secondary: %d curves collapsed (prefer=%s, auc_clipped=%d, left_censored=%d, unique_drugs=%d, unique_models=%d)",
        len(collapsed),
        sec_cfg.prefer_screen_id,
        auc_clipped_count,
        int(below_min.sum()),
        collapsed["canon_name"].nunique(),
        collapsed["depmap_id"].nunique(),
    )
    return collapsed


def build_secondary_cohorts(
    model_df: pd.DataFrame,
    sec_model_ids: set[str],
    config: PipelineConfig,
) -> dict[str, Any]:
    """Build sarcoma/subtype & solid-tumor control cohorts intersecting Secondary models."""
    df = model_df.copy()
    df["ModelID"] = df["ModelID"].astype(str).str.strip()
    for col in ("OncotreeLineage", "OncotreePrimaryDisease", "OncotreeSubtype"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        else:
            df[col] = ""

    exclude_diseases = {d.strip().lower() for d in config.cohort.exclude_primary_diseases}
    exclude_model_types = {m.strip().lower() for m in config.cohort.exclude_model_types}
    sarcoma_lineages = {l.strip().lower() for l in config.cohort.sarcoma_lineages}
    control_exclude_lineages = {l.strip().lower() for l in config.cohort.control_exclude_lineages}

    is_excl_dis = df["OncotreePrimaryDisease"].str.lower().isin(exclude_diseases)
    if exclude_model_types and "DepmapModelType" in df.columns:
        is_excl_type = (
            df["DepmapModelType"].fillna("").astype(str).str.strip().str.lower().isin(exclude_model_types)
        )
    else:
        is_excl_type = pd.Series(False, index=df.index)

    eligible = df[(~(is_excl_dis | is_excl_type)) & df["ModelID"].isin(sec_model_ids)].copy()
    if config.cohort.deduplicate_by_patient and "PatientID" in eligible.columns:
        eligible["_pid"] = eligible["PatientID"].fillna("").astype(str).str.strip()
        with_pid = eligible[eligible["_pid"] != ""].sort_values(["_pid", "ModelID"]).drop_duplicates(
            subset=["_pid"], keep="first"
        )
        without_pid = eligible[eligible["_pid"] == ""]
        eligible = pd.concat([with_pid, without_pid], ignore_index=True).drop(columns=["_pid"])

    lin_low = eligible["OncotreeLineage"].str.lower()
    sarc_df = eligible[lin_low.isin(sarcoma_lineages)].copy()
    ctrl_df = eligible[(lin_low != "") & (~lin_low.isin(control_exclude_lineages))].copy()

    groups = _build_subtype_groups(sarc_df, config)
    min_s = config.statistics.secondary.min_samples_sarcoma
    valid_subtypes: dict[str, dict[str, Any]] = {}
    dropped_subtypes: dict[str, dict[str, Any]] = {}
    for slug, info in groups.items():
        ids = info["model_ids"]
        entry = {
            "label": info["label"],
            "model_ids": ids,
            "n_sarcoma": len(ids),
        }
        if len(ids) >= min_s:
            valid_subtypes[slug] = entry
        else:
            dropped_subtypes[slug] = entry

    return {
        "control_ids": sorted(ctrl_df["ModelID"].tolist()),
        "n_control": int(len(ctrl_df)),
        "n_sarcoma_total": int(len(sarc_df)),
        "subtypes": valid_subtypes,
        "dropped_subtypes": dropped_subtypes,
    }


def summarize_secondary_for_subtype(
    sec_df: pd.DataFrame,
    sarcoma_ids: list[str],
    control_ids: list[str],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Compute AUC differential stats, MWU p-value, R2 quality, and censored IC50 potency."""
    out_cols = ["canon_name", "broad_core_id", "drug_name", *_SEC_MERGE_COLS]
    if sec_df.empty:
        return pd.DataFrame(columns=out_cols)

    sec_cfg = config.statistics.secondary
    s_set = set(sarcoma_ids)
    c_set = set(control_ids)

    sub = sec_df[sec_df["depmap_id"].isin(s_set | c_set)].copy()
    if sub.empty:
        return pd.DataFrame(columns=out_cols)
    sub["_is_sarc"] = sub["depmap_id"].isin(s_set)

    rows: list[dict[str, Any]] = []
    p_vals: list[float] = []
    for canon_name, grp in sub.groupby("canon_name", sort=True):
        s_grp = grp[grp["_is_sarc"]]
        c_grp = grp[~grp["_is_sarc"]]

        s_auc = s_grp["auc"].dropna().to_numpy(dtype=np.float64)
        c_auc = c_grp["auc"].dropna().to_numpy(dtype=np.float64)
        n_s = int(s_auc.size)
        n_c = int(c_auc.size)
        if n_s < sec_cfg.min_samples_sarcoma or n_c < sec_cfg.min_samples_control:
            continue

        s_auc_mean = float(np.mean(s_auc))
        c_auc_mean = float(np.mean(c_auc))
        s_auc_med = float(np.median(s_auc))
        c_auc_med = float(np.median(c_auc))
        auc_diff = s_auc_mean - c_auc_mean

        s_std = float(np.std(s_auc, ddof=1))
        c_std = float(np.std(c_auc, ddof=1))
        # Guard near-constant arrays to avoid SciPy catastrophic cancellation RuntimeWarning.
        if np.isclose(s_std, 0.0, atol=1e-12) and np.isclose(c_std, 0.0, atol=1e-12):
            p_val = 1.0 if np.isclose(auc_diff, 0.0, atol=1e-12) else 0.0
        else:
            _, p_raw = stats.ttest_ind(s_auc, c_auc, equal_var=False)
            p_val = float(p_raw) if np.isfinite(p_raw) else 1.0
        p_val = min(max(p_val, 0.0), 1.0)
        p_vals.append(p_val)

        if np.isclose(s_std, 0.0, atol=1e-12) and np.isclose(c_std, 0.0, atol=1e-12) and np.isclose(auc_diff, 0.0, atol=1e-12):
            mwu_p = 1.0
        else:
            try:
                _, mwu_raw = stats.mannwhitneyu(s_auc, c_auc, alternative="two-sided")
                mwu_p = float(mwu_raw) if np.isfinite(mwu_raw) else 1.0
            except ValueError:
                mwu_p = 1.0

        s_ic50 = s_grp["ic50_censored_uM"].dropna().to_numpy(dtype=np.float64)
        c_ic50 = c_grp["ic50_censored_uM"].dropna().to_numpy(dtype=np.float64)
        s_ic50_med = float(np.median(s_ic50)) if s_ic50.size > 0 else np.nan
        c_ic50_med = float(np.median(c_ic50)) if c_ic50.size > 0 else np.nan
        if np.isfinite(s_ic50_med) and s_ic50_med > 0.0 and np.isfinite(c_ic50_med):
            fold_sel = float(c_ic50_med / s_ic50_med)
        else:
            fold_sel = np.nan

        n_reached = int(s_grp["is_ic50_reached"].astype(bool).sum())
        frac_sub = (
            float(np.mean(s_ic50 < sec_cfg.potent_ic50_threshold_uM))
            if s_ic50.size > 0
            else 0.0
        )
        s_r2_arr = s_grp["r2"].dropna().to_numpy(dtype=np.float64)
        s_r2_med = float(np.median(s_r2_arr)) if s_r2_arr.size > 0 else np.nan

        screens_used = ""
        if "screen_id" in s_grp.columns:
            tokens: set[str] = set()
            for entry in s_grp["screen_id"].dropna().astype(str):
                for tok in entry.split("+"):
                    t = tok.strip()
                    if t:
                        tokens.add(t)
            screens_used = "+".join(sorted(tokens))

        potency = _classify_potency_tier(s_ic50_med, sec_cfg.max_dose_uM)
        validated = bool(
            auc_diff <= sec_cfg.min_auc_diff_max
            and p_val < config.statistics.exploratory_p_threshold
            and np.isfinite(s_ic50_med)
            and s_ic50_med < sec_cfg.max_dose_uM
            and np.isfinite(s_r2_med)
            and s_r2_med >= sec_cfg.min_median_r2
        )

        rows.append(
            {
                "canon_name": str(canon_name),
                "broad_core_id": str(grp["broad_core_id"].iloc[0]),
                "drug_name": str(grp["drug_name"].iloc[0]),
                "sec_n_sarcoma": n_s,
                "sec_n_control": n_c,
                "sec_screens_used": screens_used,
                "sec_auc_sarcoma_mean": s_auc_mean,
                "sec_auc_control_mean": c_auc_mean,
                "sec_auc_sarcoma_median": s_auc_med,
                "sec_auc_control_median": c_auc_med,
                "sec_auc_diff": auc_diff,
                "sec_auc_p_value": p_val,
                "sec_auc_mwu_p": mwu_p,
                "sec_auc_fdr": 1.0,
                "sec_ic50_sarcoma_median_uM": s_ic50_med,
                "sec_ic50_control_median_uM": c_ic50_med,
                "sec_ic50_fold_selectivity": fold_sel,
                "sec_n_sarcoma_ic50_reached": n_reached,
                "sec_frac_sub_uM": frac_sub,
                "sec_sarcoma_median_r2": s_r2_med,
                "sec_potency_tier": potency,
                "sec_validated": validated,
                "sec_fdr_validated": False,
            }
        )

    if not rows:
        return pd.DataFrame(columns=out_cols)

    _, fdrs, _, _ = multipletests(p_vals, method=config.statistics.fdr_method)
    for row, q in zip(rows, fdrs):
        row["sec_auc_fdr"] = float(q)
        row["sec_fdr_validated"] = bool(
            row["sec_validated"] and float(q) < config.statistics.fdr_threshold
        )

    res = pd.DataFrame(rows, columns=out_cols)
    res = res.sort_values(
        by=[
            "sec_fdr_validated",
            "sec_validated",
            "sec_auc_fdr",
            "sec_ic50_sarcoma_median_uM",
            "canon_name",
        ],
        ascending=[False, False, True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    return res


def enrich_primary_with_secondary(
    primary_df: pd.DataFrame,
    sec_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join Secondary dose-response metrics onto Primary drug results (idempotent)."""
    clean_primary = primary_df.drop(
        columns=[c for c in _SEC_MERGE_COLS if c in primary_df.columns], errors="ignore"
    ).copy()
    if clean_primary.empty or sec_summary_df.empty:
        for col in _SEC_MERGE_COLS:
            clean_primary[col] = (
                np.nan
                if col not in {"sec_potency_tier", "sec_screens_used", "sec_validated", "sec_fdr_validated"}
                else ""
            )
        return clean_primary

    by_name: dict[str, pd.Series] = {}
    by_core: dict[str, pd.Series] = {}
    for _, srow in sec_summary_df.iterrows():
        cn = str(srow.get("canon_name", "") or "").strip()
        if cn and cn not in by_name:
            by_name[cn] = srow
        bc = str(srow.get("broad_core_id", "") or "").strip().upper()
        if bc and bc not in by_core:
            by_core[bc] = srow

    matched_records: list[dict[str, Any]] = []
    for _, prow in clean_primary.iterrows():
        cn = canonicalize_match_name(str(prow.get("drug_name", "") or ""))
        bc = extract_broad_core_id(str(prow.get("broad_id", "") or ""))
        hit = by_name.get(cn) if cn else None
        if hit is None and bc:
            hit = by_core.get(bc)
        if hit is not None:
            matched_records.append({col: hit[col] for col in _SEC_MERGE_COLS})
        else:
            empty_rec: dict[str, Any] = {col: np.nan for col in _SEC_MERGE_COLS}
            empty_rec["sec_potency_tier"] = ""
            empty_rec["sec_screens_used"] = ""
            empty_rec["sec_validated"] = np.nan
            empty_rec["sec_fdr_validated"] = np.nan
            matched_records.append(empty_rec)

    sec_block = pd.DataFrame(matched_records, index=clean_primary.index)
    return pd.concat([clean_primary, sec_block], axis=1)


def run_analyze_secondary(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Run Step 4c PRISM Secondary integration if configured & file exists."""
    sec_filename = config.data.files.prism_secondary.filename
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    if not sec_filename:
        logger.info("PRISM Secondary filename not configured; skipping step 'secondary'.")
        return {}
    sec_path = raw_dir / sec_filename
    if not sec_path.exists():
        logger.info("PRISM Secondary file not found (%s); skipping step 'secondary'.", sec_path)
        return {}

    model_path = raw_dir / str(config.data.files.model.filename)
    model_df = pd.read_csv(model_path, low_memory=False)
    sec_df = load_secondary_dose_response(sec_path, config)
    cohorts = build_secondary_cohorts(model_df, set(sec_df["depmap_id"].unique()), config)

    target_slugs: list[str] = []
    for p in sorted(results_dir.glob("drug_candidates_all_*.csv")):
        slug = p.stem.replace("drug_candidates_all_", "", 1)
        target_slugs.append(slug)
    if not target_slugs:
        target_slugs = list(cohorts["subtypes"].keys())

    dropped = cohorts.get("dropped_subtypes", {})
    subtype_audit: dict[str, dict[str, Any]] = {}
    for slug in target_slugs:
        sub_info = cohorts["subtypes"].get(slug)
        below_min = False
        if sub_info is None:
            sec_summary = pd.DataFrame(columns=["canon_name", "broad_core_id", "drug_name", *_SEC_MERGE_COLS])
            if slug in dropped:
                n_sarc = int(dropped[slug]["n_sarcoma"])
                below_min = True
            else:
                n_sarc = 0
        else:
            sec_summary = summarize_secondary_for_subtype(
                sec_df,
                sub_info["model_ids"],
                cohorts["control_ids"],
                config,
            )
            n_sarc = int(sub_info["n_sarcoma"])
            sec_summary.to_csv(results_dir / f"drug_secondary_summary_{slug}.csv", index=False)

        n_app_total = 0
        n_app_covered = 0
        n_app_validated = 0
        n_app_sub_uM = 0
        for prefix in ("drug_candidates_all_", "drug_candidates_approved_"):
            csv_path = results_dir / f"{prefix}{slug}.csv"
            if not csv_path.exists():
                continue
            p_df = pd.read_csv(csv_path)
            merged = enrich_primary_with_secondary(p_df, sec_summary)
            merged.to_csv(csv_path, index=False)
            if prefix == "drug_candidates_approved_":
                n_app_total = int(len(merged))
                if not merged.empty:
                    ic50_s = pd.to_numeric(merged["sec_ic50_sarcoma_median_uM"], errors="coerce")
                    n_app_covered = int(merged["sec_n_sarcoma"].notna().sum())
                    n_app_validated = int(merged["sec_validated"].fillna(False).astype(bool).sum())
                    n_app_sub_uM = int(
                        (ic50_s < config.statistics.secondary.potent_ic50_threshold_uM).sum()
                    )

        subtype_audit[slug] = {
            "sec_n_sarcoma": n_sarc,
            "sec_below_min_samples": below_min,
            "sec_n_control": cohorts["n_control"],
            "sec_compounds_tested": int(len(sec_summary)),
            "sec_validated_total": int(sec_summary["sec_validated"].sum()) if not sec_summary.empty else 0,
            "sec_fdr_validated_total": int(sec_summary["sec_fdr_validated"].sum()) if not sec_summary.empty else 0,
            "primary_approved_total": n_app_total,
            "primary_approved_covered": n_app_covered,
            "primary_approved_validated": n_app_validated,
            "primary_approved_sub_uM": n_app_sub_uM,
        }
        logger.info(
            "Secondary [%s]: n_sarc=%d (below_min=%s), tested=%d, primary_app_covered=%d/%d, validated=%d, fdr_validated_total=%d",
            slug,
            n_sarc,
            below_min,
            len(sec_summary),
            n_app_covered,
            n_app_total,
            n_app_validated,
            subtype_audit[slug]["sec_fdr_validated_total"],
        )

    audit_payload = {
        "filename": sec_filename,
        "sha256": compute_sha256(sec_path),
        "prefer_screen_id": config.statistics.secondary.prefer_screen_id,
        "min_dose_uM": config.statistics.secondary.min_dose_uM,
        "max_dose_uM": config.statistics.secondary.max_dose_uM,
        "max_auc_clip": config.statistics.secondary.max_auc_clip,
        "min_median_r2": config.statistics.secondary.min_median_r2,
        "min_auc_diff_max": config.statistics.secondary.min_auc_diff_max,
        "min_samples_sarcoma": config.statistics.secondary.min_samples_sarcoma,
        "n_collapsed_curves": int(len(sec_df)),
        "n_unique_drugs": int(sec_df["canon_name"].nunique()) if not sec_df.empty else 0,
        "n_unique_models": int(sec_df["depmap_id"].nunique()) if not sec_df.empty else 0,
        "subtypes": subtype_audit,
    }
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "secondary_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit_payload
