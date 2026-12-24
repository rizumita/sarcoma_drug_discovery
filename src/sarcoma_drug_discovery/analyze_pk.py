"""Step 4e (Phase 2): Clinical PK (unbound Cmax) feasibility evaluation vs Secondary IC50."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import canonicalize_match_name

logger = logging.getLogger(__name__)

_PK_MERGE_COLS = [
    "pk_dose_regimen",
    "pk_route",
    "pk_total_cmax_uM",
    "pk_ppb_raw",
    "pk_fu_est",
    "pk_is_fu_upper_bound",
    "pk_unbound_cmax_uM",
    "pk_unbound_cmax_to_ic50_ratio",
    "pk_total_cmax_to_ic50_ratio",
    "pk_ic50_bound_type",
    "pk_feasibility_tier",
    "pk_source",
    "pk_notes",
]

_STR_COLS = {
    "pk_dose_regimen",
    "pk_route",
    "pk_ppb_raw",
    "pk_ic50_bound_type",
    "pk_feasibility_tier",
    "pk_source",
    "pk_notes",
}


def load_pk_reference(path: Path) -> dict[str, dict[str, Any]]:
    """Load clinical_pk_cmax.csv indexed by canonical drug name and pipe-separated synonyms."""
    df = pd.read_csv(path, low_memory=False)
    index: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        rec = row.to_dict()
        primary_key = canonicalize_match_name(str(rec.get("drug_name", "") or ""))
        if primary_key and primary_key not in index:
            index[primary_key] = rec
        syns_raw = str(rec.get("synonyms", "") or "")
        if syns_raw.lower() == "nan":
            syns_raw = ""
        for syn in syns_raw.split("|"):
            sk = canonicalize_match_name(syn)
            if sk and sk not in index:
                index[sk] = rec
    return index


def _safe_float(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    try:
        v = float(val)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def enrich_drugs_with_pk(
    drug_df: pd.DataFrame,
    pk_index: dict[str, dict[str, Any]],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Attach clinical PK parameters and Cmax_unbound / IC50 feasibility tier (idempotent)."""
    clean_df = drug_df.drop(
        columns=[c for c in _PK_MERGE_COLS if c in drug_df.columns], errors="ignore"
    ).copy()
    if clean_df.empty:
        for col in _PK_MERGE_COLS:
            clean_df[col] = "" if col in _STR_COLS else np.nan
        return clean_df

    pk_cfg = config.pk
    sec_min = float(config.statistics.secondary.min_dose_uM)
    sec_max = float(config.statistics.secondary.max_dose_uM)
    has_ic50_col = "sec_ic50_sarcoma_median_uM" in clean_df.columns

    records: list[dict[str, Any]] = []
    for _, row in clean_df.iterrows():
        key = canonicalize_match_name(str(row.get("drug_name", "") or ""))
        hit = pk_index.get(key) if key else None
        if hit is None:
            rec: dict[str, Any] = {c: ("" if c in _STR_COLS else np.nan) for c in _PK_MERGE_COLS}
            rec["pk_feasibility_tier"] = "Unmatched"
            records.append(rec)
            continue

        total_cmax = _safe_float(hit.get("total_cmax_uM"))
        fu_est = _safe_float(hit.get("fu_est"))
        unbound_cmax = _safe_float(hit.get("unbound_cmax_uM"))
        raw_upper = hit.get("is_fu_upper_bound", False)
        is_upper = bool(raw_upper) if pd.notna(raw_upper) else False
        notes = _clean_str(hit.get("notes"))
        notes_low = notes.lower()
        ic50 = _safe_float(row.get("sec_ic50_sarcoma_median_uM")) if has_ic50_col else np.nan

        unbound_ratio = np.nan
        total_ratio = np.nan
        bound_type = ""

        if np.isfinite(ic50) and ic50 >= sec_max:
            unbound_ratio = float(unbound_cmax / sec_max) if np.isfinite(unbound_cmax) else np.nan
            total_ratio = float(total_cmax / sec_max) if np.isfinite(total_cmax) else np.nan
            bound_type = "right_censored_upper_bound"
            tier = f"Inactive in Secondary (>{sec_max:g} uM)"
        elif not np.isfinite(unbound_cmax):
            if "gi-restricted" in notes_low or "negligible systemic" in notes_low:
                tier = "Unlikely (Non-systemic/GI)"
            else:
                tier = "PK Incomplete (Unbound NA)"
            if np.isfinite(total_cmax) and np.isfinite(ic50) and ic50 > 0.0:
                total_ratio = float(total_cmax / ic50)
        elif not np.isfinite(ic50) or ic50 <= 0.0:
            tier = "IC50 Unmeasured"
        else:
            unbound_ratio = float(unbound_cmax / ic50)
            total_ratio = float(total_cmax / ic50) if np.isfinite(total_cmax) else np.nan
            if is_upper:
                bound_type = "fu_upper_bound"
                if unbound_ratio >= pk_cfg.reachable_ratio_min:
                    tier = "Reachable (Upper Bound)"
                elif unbound_ratio >= pk_cfg.borderline_ratio_min:
                    tier = "Borderline (Upper Bound)"
                else:
                    tier = f"Unlikely (<{pk_cfg.borderline_ratio_min:g}x)"
            else:
                bound_type = "left_censored_lower_bound" if ic50 <= sec_min else "exact"
                if unbound_ratio >= pk_cfg.reachable_ratio_min:
                    tier = f"Reachable (>={pk_cfg.reachable_ratio_min:g}x)"
                elif unbound_ratio >= pk_cfg.borderline_ratio_min:
                    tier = f"Borderline ({pk_cfg.borderline_ratio_min:g}-{pk_cfg.reachable_ratio_min:g}x)"
                else:
                    tier = f"Unlikely (<{pk_cfg.borderline_ratio_min:g}x)"

        records.append(
            {
                "pk_dose_regimen": _clean_str(hit.get("dose_regimen")),
                "pk_route": _clean_str(hit.get("route")),
                "pk_total_cmax_uM": total_cmax,
                "pk_ppb_raw": _clean_str(hit.get("ppb_raw")),
                "pk_fu_est": fu_est,
                "pk_is_fu_upper_bound": is_upper,
                "pk_unbound_cmax_uM": unbound_cmax,
                "pk_unbound_cmax_to_ic50_ratio": unbound_ratio,
                "pk_total_cmax_to_ic50_ratio": total_ratio,
                "pk_ic50_bound_type": bound_type,
                "pk_feasibility_tier": tier,
                "pk_source": _clean_str(hit.get("source")),
                "pk_notes": notes,
            }
        )

    pk_block = pd.DataFrame(records, index=clean_df.index)
    return pd.concat([clean_df, pk_block], axis=1)


def _count_tier_prefix(df: pd.DataFrame, prefix: str) -> int:
    if df.empty or "pk_feasibility_tier" not in df.columns:
        return 0
    return int(df["pk_feasibility_tier"].fillna("").astype(str).str.startswith(prefix).sum())


def run_analyze_pk(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Run Step 4e PK feasibility enrichment if reference CSV is configured & exists."""
    rel = config.pk.reference_csv
    if not rel:
        logger.info("PK reference CSV not configured; skipping step 'pk'.")
        return {}
    ref_path = base_dir / rel
    if not ref_path.exists():
        logger.info("PK reference CSV not found (%s); skipping step 'pk'.", ref_path)
        return {}

    results_dir = base_dir / "results"
    proc_dir = base_dir / "data" / "processed"
    pk_index = load_pk_reference(ref_path)

    target_patterns = [
        "drug_candidates_all_*.csv",
        "drug_candidates_approved_*.csv",
        "drug_secondary_summary_*.csv",
    ]
    enriched_files: list[str] = []
    for pat in target_patterns:
        for csv_path in sorted(results_dir.glob(pat)):
            df = pd.read_csv(csv_path, low_memory=False)
            out = enrich_drugs_with_pk(df, pk_index, config)
            out.to_csv(csv_path, index=False)
            enriched_files.append(csv_path.name)

    for bm_name in (
        "biomarker_expression_drug_correlations.csv",
        "biomarker_genetic_drug_stratification.csv",
    ):
        bm_path = results_dir / bm_name
        if bm_path.exists():
            df = pd.read_csv(bm_path, low_memory=False)
            out = enrich_drugs_with_pk(df, pk_index, config)
            out.to_csv(bm_path, index=False)
            enriched_files.append(bm_path.name)

    subtype_audit: dict[str, dict[str, int]] = {}
    slugs: set[str] = set()
    for p in results_dir.glob("drug_candidates_approved_*.csv"):
        slugs.add(p.stem.replace("drug_candidates_approved_", "", 1))
    for p in results_dir.glob("drug_secondary_summary_*.csv"):
        slugs.add(p.stem.replace("drug_secondary_summary_", "", 1))

    for slug in sorted(slugs):
        app_path = results_dir / f"drug_candidates_approved_{slug}.csv"
        sec_path = results_dir / f"drug_secondary_summary_{slug}.csv"
        app_df = pd.read_csv(app_path, low_memory=False) if app_path.exists() else pd.DataFrame()
        sec_df = pd.read_csv(sec_path, low_memory=False) if sec_path.exists() else pd.DataFrame()
        sec_fdr = (
            sec_df[sec_df["sec_fdr_validated"].fillna(False).astype(bool)]
            if (not sec_df.empty and "sec_fdr_validated" in sec_df.columns)
            else pd.DataFrame()
        )
        matched_app = (
            int((app_df["pk_feasibility_tier"].fillna("") != "Unmatched").sum())
            if (not app_df.empty and "pk_feasibility_tier" in app_df.columns)
            else 0
        )
        subtype_audit[slug] = {
            "primary_approved_total": int(len(app_df)),
            "primary_approved_pk_matched": matched_app,
            "primary_approved_reachable": _count_tier_prefix(app_df, "Reachable"),
            "primary_approved_borderline": _count_tier_prefix(app_df, "Borderline"),
            "primary_approved_unlikely": _count_tier_prefix(app_df, "Unlikely"),
            "primary_approved_inactive_sec": _count_tier_prefix(app_df, "Inactive"),
            "sec_fdr_validated_total": int(len(sec_fdr)),
            "sec_fdr_validated_reachable": _count_tier_prefix(sec_fdr, "Reachable"),
            "sec_fdr_validated_borderline": _count_tier_prefix(sec_fdr, "Borderline"),
        }
        logger.info(
            "PK [%s]: app matched=%d/%d (reachable=%d, borderline=%d, unlikely=%d), sec_fdr reachable=%d/%d",
            slug,
            matched_app,
            len(app_df),
            subtype_audit[slug]["primary_approved_reachable"],
            subtype_audit[slug]["primary_approved_borderline"],
            subtype_audit[slug]["primary_approved_unlikely"],
            subtype_audit[slug]["sec_fdr_validated_reachable"],
            len(sec_fdr),
        )

    ref_meta: dict[str, Any] = {}
    ref_meta_path = ref_path.parent / "pk_reference_metadata.json"
    if ref_meta_path.exists():
        ref_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))

    audit_payload: dict[str, Any] = {
        "reference_csv": rel,
        "sha256": compute_sha256(ref_path),
        "reference_metadata": ref_meta,
        "reachable_ratio_min": config.pk.reachable_ratio_min,
        "borderline_ratio_min": config.pk.borderline_ratio_min,
        "n_reference_keys": len(pk_index),
        "enriched_files": enriched_files,
        "subtypes": subtype_audit,
    }
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "pk_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit_payload
