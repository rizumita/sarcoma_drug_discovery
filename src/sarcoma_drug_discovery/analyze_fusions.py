"""Step 4g: Sarcoma fusion gene catalog, translocation validation, and FP-RMS vs FN-RMS stratification."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sarcoma_drug_discovery.analyze_targets import compute_group_statistics
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import parse_gene_column

logger = logging.getLogger(__name__)

# Canonical sarcoma-defining gene fusions: (left_gene, right_gene) -> (label, fusion_class).
CANONICAL_SARCOMA_FUSIONS: dict[tuple[str, str], tuple[str, str]] = {
    # Ewing sarcoma (FET::ETS)
    ("EWSR1", "FLI1"): ("EWSR1::FLI1", "EWSR1/FUS::ETS"),
    ("EWSR1", "ERG"): ("EWSR1::ERG", "EWSR1/FUS::ETS"),
    ("EWSR1", "FEV"): ("EWSR1::FEV", "EWSR1/FUS::ETS"),
    ("EWSR1", "ETV1"): ("EWSR1::ETV1", "EWSR1/FUS::ETS"),
    ("EWSR1", "ETV4"): ("EWSR1::ETV4", "EWSR1/FUS::ETS"),
    ("FUS", "ERG"): ("FUS::ERG", "EWSR1/FUS::ETS"),
    ("FUS", "FEV"): ("FUS::FEV", "EWSR1/FUS::ETS"),
    # Alveolar / Fusion-positive Rhabdomyosarcoma (PAX::FOXO1 / NCOA)
    ("PAX3", "FOXO1"): ("PAX3::FOXO1", "PAX3::FOXO1"),
    ("PAX7", "FOXO1"): ("PAX7::FOXO1", "PAX7::FOXO1"),
    ("PAX3", "NCOA1"): ("PAX3::NCOA1", "PAX3::NCOA1/2"),
    ("PAX3", "NCOA2"): ("PAX3::NCOA2", "PAX3::NCOA1/2"),
    # Synovial Sarcoma (incl. SSX2B/SSX4B paralogs on chrX)
    ("SS18", "SSX1"): ("SS18::SSX1", "SS18::SSX"),
    ("SS18", "SSX2"): ("SS18::SSX2", "SS18::SSX"),
    ("SS18", "SSX2B"): ("SS18::SSX2B", "SS18::SSX"),
    ("SS18", "SSX4"): ("SS18::SSX4", "SS18::SSX"),
    ("SS18", "SSX4B"): ("SS18::SSX4B", "SS18::SSX"),
    ("SS18L1", "SSX1"): ("SS18L1::SSX1", "SS18::SSX"),
    ("SS18L1", "SSX2"): ("SS18L1::SSX2", "SS18::SSX"),
    ("SS18L1", "SSX2B"): ("SS18L1::SSX2B", "SS18::SSX"),
    # Myxoid Liposarcoma
    ("FUS", "DDIT3"): ("FUS::DDIT3", "FUS/EWSR1::DDIT3"),
    ("EWSR1", "DDIT3"): ("EWSR1::DDIT3", "FUS/EWSR1::DDIT3"),
    # CIC-rearranged / BCOR-rearranged / ASPS / CCS / DSRCT / Other
    ("CIC", "DUX4"): ("CIC::DUX4", "CIC::DUX4"),
    ("CIC", "FOXO4"): ("CIC::FOXO4", "CIC::Other"),
    ("CIC", "NUTM1"): ("CIC::NUTM1", "CIC::Other"),
    ("BCOR", "CCNB3"): ("BCOR::CCNB3", "BCOR-rearranged"),
    ("BCOR", "MAML3"): ("BCOR::MAML3", "BCOR-rearranged"),
    ("ZC3H7B", "BCOR"): ("ZC3H7B::BCOR", "BCOR-rearranged"),
    ("ASPSCR1", "TFE3"): ("ASPSCR1::TFE3", "ASPSCR1::TFE3"),
    ("EWSR1", "ATF1"): ("EWSR1::ATF1", "EWSR1::ATF1/CREB1"),
    ("EWSR1", "CREB1"): ("EWSR1::CREB1", "EWSR1::ATF1/CREB1"),
    ("EWSR1", "WT1"): ("EWSR1::WT1", "EWSR1::WT1"),
    ("NAB2", "STAT6"): ("NAB2::STAT6", "NAB2::STAT6"),
    ("COL1A1", "PDGFB"): ("COL1A1::PDGFB", "COL1A1::PDGFB"),
    ("HEY1", "NCOA2"): ("HEY1::NCOA2", "HEY1::NCOA2"),
    ("EWSR1", "NR4A3"): ("EWSR1::NR4A3", "EWSR1/TAF15::NR4A3"),
    ("TAF15", "NR4A3"): ("TAF15::NR4A3", "EWSR1/TAF15::NR4A3"),
    ("YAP1", "TFE3"): ("YAP1::TFE3", "YAP1::TFE3"),
    ("WWTR1", "CAMTA1"): ("WWTR1::CAMTA1", "WWTR1::CAMTA1"),
}

FP_RMS_CLASSES = {"PAX3::FOXO1", "PAX7::FOXO1", "PAX3::NCOA1/2"}

_GENE_SYMBOL_RE = re.compile(r"^\s*([A-Za-z0-9._-]+)")


def _extract_symbol_from_field(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if not s:
        return ""
    m = _GENE_SYMBOL_RE.match(s)
    return m.group(1).upper() if m else s.split("(")[0].strip().upper()


def parse_fusion_partners(
    fusion_name: object,
    left_gene: object = None,
    right_gene: object = None,
) -> tuple[str, str]:
    """Parse DepMap fusion row into normalized (left_symbol, right_symbol)."""
    name_str = "" if fusion_name is None or (isinstance(fusion_name, float) and np.isnan(fusion_name)) else str(fusion_name).strip()
    for sep in ("--", "::"):
        if sep in name_str:
            parts = name_str.split(sep, 1)
            left = parts[0].strip().upper()
            right = parts[1].strip().upper()
            if left and right:
                return left, right
    return _extract_symbol_from_field(left_gene), _extract_symbol_from_field(right_gene)


def match_canonical_fusion(left: str, right: str) -> tuple[str, str, bool] | None:
    """Match (left, right) to canonical sarcoma fusion dictionary, checking reciprocals.

    Returns (display_label, fusion_class, is_reciprocal) or None.
    """
    pair = (left.upper(), right.upper())
    if pair in CANONICAL_SARCOMA_FUSIONS:
        lbl, fcls = CANONICAL_SARCOMA_FUSIONS[pair]
        return lbl, fcls, False
    rev = (pair[1], pair[0])
    if rev in CANONICAL_SARCOMA_FUSIONS:
        lbl, fcls = CANONICAL_SARCOMA_FUSIONS[rev]
        return f"{lbl} (reciprocal)", fcls, True
    return None


def _compute_single_feature_stats(
    s_vals: np.ndarray,
    c_vals: np.ndarray,
) -> dict[str, float]:
    s_fin = s_vals[np.isfinite(s_vals)]
    c_fin = c_vals[np.isfinite(c_vals)]
    ns, nc = len(s_fin), len(c_fin)
    if ns == 0 or nc == 0:
        return {"n_s": ns, "n_c": nc, "s_mean": np.nan, "c_mean": np.nan, "diff": np.nan, "p": np.nan, "mwu_p": np.nan}
    s_mean = float(np.mean(s_fin))
    c_mean = float(np.mean(c_fin))
    diff = s_mean - c_mean
    if ns >= 2 and nc >= 2:
        t_res = stats.ttest_ind(s_fin, c_fin, equal_var=False)
        p_val = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
        try:
            mwu_res = stats.mannwhitneyu(s_fin, c_fin, alternative="two-sided")
            mwu_p = float(mwu_res.pvalue)
        except Exception:
            mwu_p = np.nan
    else:
        p_val, mwu_p = np.nan, np.nan
    return {"n_s": ns, "n_c": nc, "s_mean": s_mean, "c_mean": c_mean, "diff": diff, "p": p_val, "mwu_p": mwu_p}


_LINEAGE_EXPECTED_DISEASE: dict[str, str] = {
    "SS18::SSX": "synovial",
    "EWSR1/FUS::ETS": "ewing",
    "PAX3::FOXO1": "rhabdomyosarcoma",
    "PAX7::FOXO1": "rhabdomyosarcoma",
    "PAX3::NCOA1/2": "rhabdomyosarcoma",
    "CIC::DUX4": "cic-dux4",
    "ASPSCR1::TFE3": "alveolar soft part",
    "EWSR1::ATF1/CREB1": "clear cell",
}


def _build_concordance_flag(
    primary_disease: str,
    subtype: str,
    has_rnaseq: bool,
    primary_fusion_class: str,
    rms_fusion_group: str,
) -> str:
    if not has_rnaseq:
        return "RNA-seq Unmeasured"
    dl = primary_disease.strip().lower()
    sl = subtype.strip().lower()
    # Lineage-mismatch QC check when a canonical disease-defining fusion appears in an unexpected disease.
    expected_sub = _LINEAGE_EXPECTED_DISEASE.get(primary_fusion_class)
    if expected_sub is not None and expected_sub not in dl:
        return f"Discordant (Lineage Mismatch: {primary_fusion_class} in {primary_disease})"
    if "ewing" in dl:
        return "Concordant" if primary_fusion_class == "EWSR1/FUS::ETS" else "Discordant (No ETS Fusion)"
    if "synovial" in dl:
        return "Concordant" if primary_fusion_class == "SS18::SSX" else "Discordant (No SS18::SSX)"
    if "rhabdomyosarcoma" in dl:
        if "alveolar" in sl:
            return "Concordant (ARMS/FP-RMS)" if rms_fusion_group == "FP-RMS" else "FN-ARMS (No PAX-FOXO1)"
        if "embryonal" in sl:
            return "Concordant (ERMS/FN-RMS)" if rms_fusion_group == "FN-RMS" else "Discordant (ERMS w/ PAX-FOXO1)"
        return rms_fusion_group
    if primary_fusion_class != "No Canonical Fusion":
        return f"Canonical ({primary_fusion_class})"
    return "No Canonical Fusion"


def build_fusion_catalog(
    model_df: pd.DataFrame,
    fusion_df: pd.DataFrame,
    config: PipelineConfig,
    *,
    rnaseq_model_ids: set[str],
    crispr_all_ids: set[str],
    prism_all_ids: set[str],
    crispr_dedup_ids: set[str],
    prism_dedup_ids: set[str],
) -> pd.DataFrame:
    """Build sarcoma cell-line fusion catalog with strict RNA-seq coverage guards."""
    f_cfg = config.statistics.fusions
    m = model_df.copy()
    m["ModelID"] = m["ModelID"].astype(str).str.strip()
    m["OncotreeLineage"] = m["OncotreeLineage"].fillna("").astype(str).str.strip()
    m["OncotreePrimaryDisease"] = m["OncotreePrimaryDisease"].fillna("").astype(str).str.strip()
    m["OncotreeSubtype"] = m["OncotreeSubtype"].fillna("").astype(str).str.strip()

    sarc_mask = m["OncotreeLineage"].isin(config.cohort.sarcoma_lineages)
    if config.cohort.exclude_primary_diseases:
        excl_d = {x.strip().lower() for x in config.cohort.exclude_primary_diseases}
        sarc_mask &= ~m["OncotreePrimaryDisease"].str.lower().isin(excl_d)
    if config.cohort.exclude_model_types and "ModelType" in m.columns:
        excl_t = {x.strip().lower() for x in config.cohort.exclude_model_types}
        sarc_mask &= ~m["ModelType"].fillna("").astype(str).str.strip().str.lower().isin(excl_t)

    sarc_models = m.loc[sarc_mask].drop_duplicates(subset=["ModelID"]).copy()
    sarc_id_set = set(sarc_models["ModelID"])

    # Filter fusion calls to sarcoma models and min_ffpm.
    per_model_total: dict[str, int] = {}
    per_model_canon: dict[str, list[tuple[str, str, bool, float]]] = {}
    if not fusion_df.empty:
        fdf = fusion_df.copy()
        fdf["ModelID"] = fdf["ModelID"].astype(str).str.strip()
        fdf = fdf[fdf["ModelID"].isin(sarc_id_set)]
        ffpm_vals = pd.to_numeric(fdf["FFPM"], errors="coerce") if "FFPM" in fdf.columns else pd.Series(np.nan, index=fdf.index)
        fdf["ffpm_num"] = ffpm_vals
        if f_cfg.min_ffpm > 0.0:
            fdf = fdf[fdf["ffpm_num"].isna() | (fdf["ffpm_num"] >= f_cfg.min_ffpm)]

        for row in fdf.itertuples(index=False):
            mid = str(row.ModelID)
            per_model_total[mid] = per_model_total.get(mid, 0) + 1
            left, right = parse_fusion_partners(
                getattr(row, "FusionName", None),
                getattr(row, "LeftGene", None),
                getattr(row, "RightGene", None),
            )
            matched = match_canonical_fusion(left, right)
            if matched is not None:
                lbl, fcls, is_rec = matched
                ffpm_v = float(row.ffpm_num) if pd.notna(row.ffpm_num) else 0.0
                per_model_canon.setdefault(mid, []).append((lbl, fcls, is_rec, ffpm_v))

    rows: list[dict[str, Any]] = []
    for _, mr in sarc_models.iterrows():
        mid = str(mr["ModelID"])
        disease = str(mr["OncotreePrimaryDisease"])
        subtype = str(mr["OncotreeSubtype"])
        cell_name = str(mr.get("CellLineName", "") or "")
        is_rms = "rhabdomyosarcoma" in disease.lower()
        has_rna = mid in rnaseq_model_ids
        n_total = per_model_total.get(mid, 0)
        canon_hits = per_model_canon.get(mid, [])

        # Sort hits: canonical (non-reciprocal) first, then descending FFPM.
        canon_hits_sorted = sorted(canon_hits, key=lambda x: (1 if x[2] else 0, -x[3], x[0]))
        if not has_rna:
            detected_str = ""
            max_ffpm = np.nan
            primary_class = "RNA-seq Unmeasured"
            rms_group = "Unmeasured" if is_rms else ""
        elif canon_hits_sorted:
            # Deduplicate labels keeping highest FFPM / canonical orientation.
            seen_lbls: list[str] = []
            for lbl, _, _, _ in canon_hits_sorted:
                if lbl not in seen_lbls:
                    seen_lbls.append(lbl)
            detected_str = "; ".join(seen_lbls)
            max_ffpm = max(x[3] for x in canon_hits_sorted)
            primary_class = canon_hits_sorted[0][1]
            if is_rms:
                has_fp = any(x[1] in FP_RMS_CLASSES for x in canon_hits_sorted)
                rms_group = "FP-RMS" if has_fp else "FN-RMS"
            else:
                rms_group = ""
        else:
            detected_str = ""
            max_ffpm = np.nan
            primary_class = "No Canonical Fusion"
            rms_group = "FN-RMS" if is_rms else ""

        conc = _build_concordance_flag(disease, subtype, has_rna, primary_class, rms_group)
        rows.append(
            {
                "ModelID": mid,
                "CellLineName": cell_name,
                "OncotreePrimaryDisease": disease,
                "OncotreeSubtype": subtype,
                "in_crispr": mid in crispr_all_ids,
                "in_prism": mid in prism_all_ids,
                "in_crispr_dedup_cohort": mid in crispr_dedup_ids,
                "in_prism_dedup_cohort": mid in prism_dedup_ids,
                "has_rnaseq": has_rna,
                "n_total_fusions": n_total,
                "detected_canonical_fusions": detected_str,
                "max_canonical_ffpm": round(max_ffpm, 4) if pd.notna(max_ffpm) else np.nan,
                "primary_fusion_class": primary_class,
                "rms_fusion_group": rms_group,
                "concordance_flag": conc,
            }
        )

    out_cols = [
        "ModelID",
        "CellLineName",
        "OncotreePrimaryDisease",
        "OncotreeSubtype",
        "in_crispr",
        "in_prism",
        "in_crispr_dedup_cohort",
        "in_prism_dedup_cohort",
        "has_rnaseq",
        "n_total_fusions",
        "detected_canonical_fusions",
        "max_canonical_ffpm",
        "primary_fusion_class",
        "rms_fusion_group",
        "concordance_flag",
    ]
    if not rows:
        return pd.DataFrame(columns=out_cols)
    return pd.DataFrame(rows, columns=out_cols).sort_values(
        by=["OncotreePrimaryDisease", "OncotreeSubtype", "CellLineName", "ModelID"]
    ).reset_index(drop=True)


def _compare_rms_crispr(
    crispr_df: pd.DataFrame,
    fp_ids: list[str],
    fn_ids: list[str],
    ctrl_ids: list[str],
    common_essentials: set[str],
    config: PipelineConfig,
) -> pd.DataFrame:
    f_cfg = config.statistics.fusions
    spotlight_set = {g.strip().upper() for g in f_cfg.rms_spotlight_genes}
    out_cols = [
        "gene_symbol",
        "entrez_id",
        "feature",
        "is_common_essential",
        "is_spotlight",
        "fp_n",
        "fn_n",
        "ctrl_n",
        "fp_mean",
        "fn_mean",
        "ctrl_mean",
        "fp_vs_ctrl_diff",
        "fp_vs_ctrl_p",
        "fp_vs_ctrl_fdr",
        "fn_vs_ctrl_diff",
        "fn_vs_ctrl_p",
        "fn_vs_ctrl_fdr",
        "fp_vs_fn_diff",
        "fp_vs_fn_p",
        "fp_vs_fn_fdr",
        "fp_vs_fn_mwu_p",
        "selective_group",
    ]
    if crispr_df.empty or len(fp_ids) < f_cfg.min_samples_fusion_group or len(fn_ids) < f_cfg.min_samples_fusion_group:
        return pd.DataFrame(columns=out_cols)

    ce_upper = {g.strip().upper() for g in common_essentials}
    non_ce_cols = [c for c in crispr_df.columns if parse_gene_column(c)[0] not in ce_upper]
    non_ce_mat = crispr_df[non_ce_cols]

    fp_vs_ctrl = compute_group_statistics(
        non_ce_mat,
        fp_ids,
        ctrl_ids,
        min_samples_sarcoma=f_cfg.min_samples_fusion_group,
        min_samples_control=f_cfg.min_samples_control,
        fdr_method=config.statistics.fdr_method,
    )
    fn_vs_ctrl = compute_group_statistics(
        non_ce_mat,
        fn_ids,
        ctrl_ids,
        min_samples_sarcoma=f_cfg.min_samples_fusion_group,
        min_samples_control=f_cfg.min_samples_control,
        fdr_method=config.statistics.fdr_method,
    )
    fp_vs_fn = compute_group_statistics(
        non_ce_mat,
        fp_ids,
        fn_ids,
        min_samples_sarcoma=f_cfg.min_samples_fusion_group,
        min_samples_control=f_cfg.min_samples_fusion_group,
        fdr_method=config.statistics.fdr_method,
    )

    if fp_vs_fn.empty:
        return pd.DataFrame(columns=out_cols)

    merged = fp_vs_fn[
        ["feature", "n_sarcoma", "n_control", "sarcoma_mean", "control_mean", "mean_diff", "p_value", "fdr", "mwu_p"]
    ].rename(
        columns={
            "n_sarcoma": "fp_n",
            "n_control": "fn_n",
            "sarcoma_mean": "fp_mean",
            "control_mean": "fn_mean",
            "mean_diff": "fp_vs_fn_diff",
            "p_value": "fp_vs_fn_p",
            "fdr": "fp_vs_fn_fdr",
            "mwu_p": "fp_vs_fn_mwu_p",
        }
    )

    if not fp_vs_ctrl.empty:
        merged = merged.merge(
            fp_vs_ctrl[["feature", "n_control", "control_mean", "mean_diff", "p_value", "fdr"]].rename(
                columns={
                    "n_control": "ctrl_n",
                    "control_mean": "ctrl_mean",
                    "mean_diff": "fp_vs_ctrl_diff",
                    "p_value": "fp_vs_ctrl_p",
                    "fdr": "fp_vs_ctrl_fdr",
                }
            ),
            on="feature",
            how="left",
        )
    else:
        for col in ("ctrl_n", "ctrl_mean", "fp_vs_ctrl_diff", "fp_vs_ctrl_p", "fp_vs_ctrl_fdr"):
            merged[col] = np.nan

    if not fn_vs_ctrl.empty:
        merged = merged.merge(
            fn_vs_ctrl[["feature", "mean_diff", "p_value", "fdr"]].rename(
                columns={
                    "mean_diff": "fn_vs_ctrl_diff",
                    "p_value": "fn_vs_ctrl_p",
                    "fdr": "fn_vs_ctrl_fdr",
                }
            ),
            on="feature",
            how="left",
        )
    else:
        for col in ("fn_vs_ctrl_diff", "fn_vs_ctrl_p", "fn_vs_ctrl_fdr"):
            merged[col] = np.nan

    parsed = [parse_gene_column(c) for c in merged["feature"].astype(str)]
    merged["gene_symbol"] = [p[0] for p in parsed]
    merged["entrez_id"] = [p[1] or "" for p in parsed]
    merged["is_common_essential"] = False
    merged["is_spotlight"] = merged["gene_symbol"].isin(spotlight_set)

    # Append spotlight genes that were filtered out as Common Essentials (e.g., GPX4)
    # without polluting non-CE FDR denominators.
    ce_spotlight_rows: list[dict[str, Any]] = []
    present_non_ce_syms = set(merged["gene_symbol"])
    for col in crispr_df.columns:
        sym, entrez = parse_gene_column(col)
        if sym in spotlight_set and sym not in present_non_ce_syms:
            fp_v = crispr_df.loc[[i for i in fp_ids if i in crispr_df.index], col].to_numpy(dtype=np.float64)
            fn_v = crispr_df.loc[[i for i in fn_ids if i in crispr_df.index], col].to_numpy(dtype=np.float64)
            ct_v = crispr_df.loc[[i for i in ctrl_ids if i in crispr_df.index], col].to_numpy(dtype=np.float64)
            st_ff = _compute_single_feature_stats(fp_v, fn_v)
            st_fc = _compute_single_feature_stats(fp_v, ct_v)
            st_nc = _compute_single_feature_stats(fn_v, ct_v)
            ce_spotlight_rows.append(
                {
                    "gene_symbol": sym,
                    "entrez_id": entrez or "",
                    "feature": str(col),
                    "is_common_essential": sym in ce_upper,
                    "is_spotlight": True,
                    "fp_n": st_ff["n_s"],
                    "fn_n": st_ff["n_c"],
                    "ctrl_n": st_fc["n_c"],
                    "fp_mean": st_ff["s_mean"],
                    "fn_mean": st_ff["c_mean"],
                    "ctrl_mean": st_fc["c_mean"],
                    "fp_vs_ctrl_diff": st_fc["diff"],
                    "fp_vs_ctrl_p": st_fc["p"],
                    "fp_vs_ctrl_fdr": np.nan,
                    "fn_vs_ctrl_diff": st_nc["diff"],
                    "fn_vs_ctrl_p": st_nc["p"],
                    "fn_vs_ctrl_fdr": np.nan,
                    "fp_vs_fn_diff": st_ff["diff"],
                    "fp_vs_fn_p": st_ff["p"],
                    "fp_vs_fn_fdr": np.nan,
                    "fp_vs_fn_mwu_p": st_ff["mwu_p"],
                }
            )
    if ce_spotlight_rows:
        merged = pd.concat([merged, pd.DataFrame(ce_spotlight_rows)], ignore_index=True)

    def _tag_selective(r: pd.Series) -> str:
        fp_m = r.get("fp_mean")
        fn_m = r.get("fn_mean")
        diff_ff = r.get("fp_vs_fn_diff")
        p_ff = r.get("fp_vs_fn_p")
        diff_fc = r.get("fp_vs_ctrl_diff")
        diff_nc = r.get("fn_vs_ctrl_diff")
        if pd.notna(p_ff) and p_ff < 0.05 and pd.notna(diff_ff) and diff_ff <= -0.2 and pd.notna(fp_m) and fp_m < -0.5:
            return "FP-RMS selective"
        if pd.notna(p_ff) and p_ff < 0.05 and pd.notna(diff_ff) and diff_ff >= 0.2 and pd.notna(fn_m) and fn_m < -0.5:
            return "FN-RMS selective"
        if (
            pd.notna(fp_m) and fp_m < -0.5
            and pd.notna(fn_m) and fn_m < -0.5
            and pd.notna(diff_fc) and diff_fc <= -0.2
            and pd.notna(diff_nc) and diff_nc <= -0.2
        ):
            return "Shared RMS dependency"
        return "Other"

    merged["selective_group"] = merged.apply(_tag_selective, axis=1)
    return merged[out_cols].sort_values(
        by=["fp_vs_fn_p", "fp_vs_fn_diff"], ascending=[True, True], na_position="last"
    ).reset_index(drop=True)


def _compare_rms_prism(
    prism_df: pd.DataFrame,
    prism_meta: pd.DataFrame,
    fp_ids: list[str],
    fn_ids: list[str],
    ctrl_ids: list[str],
    results_dir: Path,
    config: PipelineConfig,
) -> pd.DataFrame:
    f_cfg = config.statistics.fusions
    out_cols = [
        "compound_key",
        "drug_name",
        "clinical_phase_norm",
        "is_approved",
        "tier",
        "moa",
        "target",
        "fp_n",
        "fn_n",
        "ctrl_n",
        "fp_mean",
        "fn_mean",
        "ctrl_mean",
        "fp_vs_ctrl_diff",
        "fp_vs_ctrl_p",
        "fp_vs_ctrl_fdr",
        "fn_vs_ctrl_diff",
        "fn_vs_ctrl_p",
        "fn_vs_ctrl_fdr",
        "fp_vs_fn_diff",
        "fp_vs_fn_p",
        "fp_vs_fn_fdr",
        "fp_vs_fn_mwu_p",
        "sec_ic50_sarcoma_median_uM",
        "pk_feasibility_tier",
    ]
    if prism_df.empty or len(fp_ids) < f_cfg.min_samples_fusion_group or len(fn_ids) < f_cfg.min_samples_fusion_group:
        return pd.DataFrame(columns=out_cols)

    fp_vs_ctrl = compute_group_statistics(
        prism_df,
        fp_ids,
        ctrl_ids,
        min_samples_sarcoma=f_cfg.min_samples_fusion_group,
        min_samples_control=f_cfg.min_samples_control,
        fdr_method=config.statistics.fdr_method,
    )
    fn_vs_ctrl = compute_group_statistics(
        prism_df,
        fn_ids,
        ctrl_ids,
        min_samples_sarcoma=f_cfg.min_samples_fusion_group,
        min_samples_control=f_cfg.min_samples_control,
        fdr_method=config.statistics.fdr_method,
    )
    fp_vs_fn = compute_group_statistics(
        prism_df,
        fp_ids,
        fn_ids,
        min_samples_sarcoma=f_cfg.min_samples_fusion_group,
        min_samples_control=f_cfg.min_samples_fusion_group,
        fdr_method=config.statistics.fdr_method,
    )
    if fp_vs_fn.empty:
        return pd.DataFrame(columns=out_cols)

    merged = fp_vs_fn[
        ["feature", "n_sarcoma", "n_control", "sarcoma_mean", "control_mean", "mean_diff", "p_value", "fdr", "mwu_p"]
    ].rename(
        columns={
            "feature": "compound_key",
            "n_sarcoma": "fp_n",
            "n_control": "fn_n",
            "sarcoma_mean": "fp_mean",
            "control_mean": "fn_mean",
            "mean_diff": "fp_vs_fn_diff",
            "p_value": "fp_vs_fn_p",
            "fdr": "fp_vs_fn_fdr",
            "mwu_p": "fp_vs_fn_mwu_p",
        }
    )

    if not fp_vs_ctrl.empty:
        merged = merged.merge(
            fp_vs_ctrl[["feature", "n_control", "control_mean", "mean_diff", "p_value", "fdr"]].rename(
                columns={
                    "feature": "compound_key",
                    "n_control": "ctrl_n",
                    "control_mean": "ctrl_mean",
                    "mean_diff": "fp_vs_ctrl_diff",
                    "p_value": "fp_vs_ctrl_p",
                    "fdr": "fp_vs_ctrl_fdr",
                }
            ),
            on="compound_key",
            how="left",
        )
    else:
        for col in ("ctrl_n", "ctrl_mean", "fp_vs_ctrl_diff", "fp_vs_ctrl_p", "fp_vs_ctrl_fdr"):
            merged[col] = np.nan

    if not fn_vs_ctrl.empty:
        merged = merged.merge(
            fn_vs_ctrl[["feature", "mean_diff", "p_value", "fdr"]].rename(
                columns={
                    "feature": "compound_key",
                    "mean_diff": "fn_vs_ctrl_diff",
                    "p_value": "fn_vs_ctrl_p",
                    "fdr": "fn_vs_ctrl_fdr",
                }
            ),
            on="compound_key",
            how="left",
        )
    else:
        for col in ("fn_vs_ctrl_diff", "fn_vs_ctrl_p", "fn_vs_ctrl_fdr"):
            merged[col] = np.nan

    # Basic metadata from prism_meta
    if not prism_meta.empty and "compound_key" in prism_meta.columns:
        meta_cols = [c for c in ("compound_key", "drug_name", "moa", "target", "clinical_phase_raw") if c in prism_meta.columns]
        merged = merged.merge(
            prism_meta[meta_cols].drop_duplicates(subset=["compound_key"]),
            on="compound_key",
            how="left",
        )

    # Enrich with clinical annotations from RMS (fallback pan_sarcoma) drug candidates CSV
    annot_path = results_dir / "drug_candidates_all_rhabdomyosarcoma.csv"
    if not annot_path.exists():
        annot_path = results_dir / "drug_candidates_all_pan_sarcoma.csv"
    if annot_path.exists():
        adf = pd.read_csv(annot_path, low_memory=False)
        keep = [
            c
            for c in (
                "compound_key",
                "clinical_phase_norm",
                "is_approved",
                "tier",
                "sec_ic50_sarcoma_median_uM",
                "pk_feasibility_tier",
            )
            if c in adf.columns
        ]
        if "compound_key" in keep:
            merged = merged.merge(adf[keep].drop_duplicates(subset=["compound_key"]), on="compound_key", how="left")

    for col in out_cols:
        if col not in merged.columns:
            merged[col] = np.nan if col not in {"drug_name", "clinical_phase_norm", "tier", "moa", "target", "pk_feasibility_tier"} else ""
    return merged[out_cols].sort_values(
        by=["fp_vs_fn_p", "fp_vs_fn_diff"], ascending=[True, True], na_position="last"
    ).reset_index(drop=True)


def run_analyze_fusions(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Execute Step 4g: Fusion catalog, canonical validation, and FP-RMS vs FN-RMS stratification."""
    base_dir = Path(base_dir)
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    audit_path = processed_dir / "fusion_audit.json"

    f_cfg = config.statistics.fusions
    fus_filename = config.data.files.omics_fusion.filename
    fus_path = raw_dir / fus_filename if fus_filename else None

    if not f_cfg.enabled or fus_path is None or not fus_path.exists():
        if audit_path.exists():
            audit_path.unlink()
        logger.info("Fusion step skipped (enabled=%s, file=%s).", f_cfg.enabled, fus_filename)
        return {}

    model_path = raw_dir / (config.data.files.model.filename or "Model.csv")
    summary_path = processed_dir / "preprocess_summary.json"
    crispr_path = processed_dir / "crispr_matrix.csv"
    prism_path = processed_dir / "prism_matrix.csv"
    prism_meta_path = processed_dir / "prism_meta.csv"

    model_df = pd.read_csv(model_path, low_memory=False)
    fusion_df = pd.read_csv(fus_path, low_memory=False)
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    # RNA-seq coverage: union of ModelIDs in fusion table and expression matrix (first col only).
    rnaseq_ids: set[str] = set(fusion_df["ModelID"].dropna().astype(str).str.strip()) if "ModelID" in fusion_df.columns else set()
    expr_filename = config.data.files.omics_expression.filename
    if expr_filename:
        expr_path = raw_dir / expr_filename
        if expr_path.exists():
            expr_id_df = pd.read_csv(expr_path, usecols=[0])
            rnaseq_ids.update(expr_id_df.iloc[:, 0].dropna().astype(str).str.strip())

    crispr_df = pd.read_csv(crispr_path, index_col=0) if crispr_path.exists() else pd.DataFrame()
    prism_df = pd.read_csv(prism_path, index_col=0) if prism_path.exists() else pd.DataFrame()
    prism_meta = pd.read_csv(prism_meta_path, low_memory=False) if prism_meta_path.exists() else pd.DataFrame()

    crispr_all_ids = set(crispr_df.index.astype(str))
    prism_all_ids = set(prism_df.index.astype(str))

    cohorts = summary.get("cohorts", {})
    c_cohort = cohorts.get("crispr", {})
    p_cohort = cohorts.get("prism", {})
    c_dedup = set(c_cohort.get("subtypes", {}).get("pan_sarcoma", {}).get("model_ids", [])) or crispr_all_ids
    p_dedup = set(p_cohort.get("subtypes", {}).get("pan_sarcoma", {}).get("model_ids", [])) or prism_all_ids

    catalog = build_fusion_catalog(
        model_df,
        fusion_df,
        config,
        rnaseq_model_ids=rnaseq_ids,
        crispr_all_ids=crispr_all_ids,
        prism_all_ids=prism_all_ids,
        crispr_dedup_ids=c_dedup,
        prism_dedup_ids=p_dedup,
    )
    catalog_path = results_dir / "fusion_cell_line_catalog.csv"
    catalog.to_csv(catalog_path, index=False)

    # Deduplicated RMS IDs for CRISPR & PRISM comparisons.
    rms_group_map = dict(zip(catalog["ModelID"], catalog["rms_fusion_group"]))
    rms_crispr_ids = c_cohort.get("subtypes", {}).get("rhabdomyosarcoma", {}).get("model_ids")
    if not rms_crispr_ids:
        rms_crispr_ids = [m for m in catalog.loc[catalog["rms_fusion_group"] != "", "ModelID"] if m in crispr_all_ids]
    rms_prism_ids = p_cohort.get("subtypes", {}).get("rhabdomyosarcoma", {}).get("model_ids")
    if not rms_prism_ids:
        rms_prism_ids = [m for m in catalog.loc[catalog["rms_fusion_group"] != "", "ModelID"] if m in prism_all_ids]

    fp_crispr = [m for m in rms_crispr_ids if rms_group_map.get(m) == "FP-RMS"]
    fn_crispr = [m for m in rms_crispr_ids if rms_group_map.get(m) == "FN-RMS"]
    unm_crispr = [m for m in rms_crispr_ids if rms_group_map.get(m) == "Unmeasured"]
    ctrl_crispr = list(c_cohort.get("control_ids", []))

    fp_prism = [m for m in rms_prism_ids if rms_group_map.get(m) == "FP-RMS"]
    fn_prism = [m for m in rms_prism_ids if rms_group_map.get(m) == "FN-RMS"]
    unm_prism = [m for m in rms_prism_ids if rms_group_map.get(m) == "Unmeasured"]
    ctrl_prism = list(p_cohort.get("control_ids", []))

    common_essentials = set(summary.get("common_essentials", []))

    rms_crispr_df = _compare_rms_crispr(crispr_df, fp_crispr, fn_crispr, ctrl_crispr, common_essentials, config)
    rms_crispr_path = results_dir / "fusion_rms_crispr_comparison.csv"
    rms_crispr_df.to_csv(rms_crispr_path, index=False)

    rms_prism_df = _compare_rms_prism(prism_df, prism_meta, fp_prism, fn_prism, ctrl_prism, results_dir, config)
    rms_prism_path = results_dir / "fusion_rms_prism_comparison.csv"
    rms_prism_df.to_csv(rms_prism_path, index=False)

    # Audit summaries
    by_disease: dict[str, dict[str, int]] = {}
    if not catalog.empty:
        ct = pd.crosstab(catalog["OncotreePrimaryDisease"], catalog["primary_fusion_class"])
        by_disease = {str(idx): {str(col): int(ct.loc[idx, col]) for col in ct.columns if int(ct.loc[idx, col]) > 0} for idx in ct.index}

    rms_cat = catalog[catalog["rms_fusion_group"] != ""]
    rms_hist_matrix: dict[str, dict[str, int]] = {}
    if not rms_cat.empty:
        rct = pd.crosstab(rms_cat["OncotreeSubtype"], rms_cat["rms_fusion_group"])
        rms_hist_matrix = {str(idx): {str(col): int(rct.loc[idx, col]) for col in rct.columns} for idx in rct.index}

    conc_counts = {str(k): int(v) for k, v in catalog["concordance_flag"].value_counts().items()} if not catalog.empty else {}
    qc_discordant: list[dict[str, Any]] = []
    if not catalog.empty:
        qc_mask = catalog["concordance_flag"].astype(str).str.startswith(("Discordant", "FN-ARMS"))
        for _, qr in catalog.loc[qc_mask].iterrows():
            qc_discordant.append(
                {
                    "ModelID": str(qr["ModelID"]),
                    "CellLineName": str(qr["CellLineName"]),
                    "OncotreePrimaryDisease": str(qr["OncotreePrimaryDisease"]),
                    "in_crispr_dedup_cohort": bool(qr["in_crispr_dedup_cohort"]),
                    "in_prism_dedup_cohort": bool(qr["in_prism_dedup_cohort"]),
                    "detected_canonical_fusions": str(qr["detected_canonical_fusions"]),
                    "max_canonical_ffpm": float(qr["max_canonical_ffpm"]) if pd.notna(qr["max_canonical_ffpm"]) else None,
                    "concordance_flag": str(qr["concordance_flag"]),
                }
            )

    audit: dict[str, Any] = {
        "enabled": True,
        "filename": fus_filename,
        "sha256": compute_sha256(fus_path),
        "min_ffpm": f_cfg.min_ffpm,
        "total_sarcoma_models": int(len(catalog)),
        "rnaseq_covered_models": int(catalog["has_rnaseq"].sum()) if not catalog.empty else 0,
        "canonical_fusion_detected_models": int((~catalog["primary_fusion_class"].isin(["No Canonical Fusion", "RNA-seq Unmeasured"])).sum()) if not catalog.empty else 0,
        "fusion_counts_by_disease": by_disease,
        "rms_histology_vs_fusion": rms_hist_matrix,
        "concordance_counts": conc_counts,
        "qc_discordant_models": qc_discordant,
        "rms_groups": {
            "crispr": {
                "fp_rms_ids": fp_crispr,
                "fn_rms_ids": fn_crispr,
                "unmeasured_ids": unm_crispr,
                "fp_n": len(fp_crispr),
                "fn_n": len(fn_crispr),
                "unmeasured_n": len(unm_crispr),
                "ctrl_n": len(ctrl_crispr),
            },
            "prism": {
                "fp_rms_ids": fp_prism,
                "fn_rms_ids": fn_prism,
                "unmeasured_ids": unm_prism,
                "fp_n": len(fp_prism),
                "fn_n": len(fn_prism),
                "unmeasured_n": len(unm_prism),
                "ctrl_n": len(ctrl_prism),
            },
        },
        "n_crispr_genes_compared": int(len(rms_crispr_df)),
        "n_prism_drugs_compared": int(len(rms_prism_df)),
        "n_fp_selective_crispr": int((rms_crispr_df["selective_group"] == "FP-RMS selective").sum()) if not rms_crispr_df.empty else 0,
        "n_fn_selective_crispr": int((rms_crispr_df["selective_group"] == "FN-RMS selective").sum()) if not rms_crispr_df.empty else 0,
        "n_shared_rms_crispr": int((rms_crispr_df["selective_group"] == "Shared RMS dependency").sum()) if not rms_crispr_df.empty else 0,
        "output_files": {
            "catalog": catalog_path.name,
            "rms_crispr": rms_crispr_path.name,
            "rms_prism": rms_prism_path.name,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Fusion analysis complete: %d sarcoma models (%d RNA-seq covered), RMS CRISPR FP=%d/FN=%d/Unm=%d, PRISM FP=%d/FN=%d/Unm=%d.",
        audit["total_sarcoma_models"],
        audit["rnaseq_covered_models"],
        len(fp_crispr),
        len(fn_crispr),
        len(unm_crispr),
        len(fp_prism),
        len(fn_prism),
        len(unm_prism),
    )
    return audit
