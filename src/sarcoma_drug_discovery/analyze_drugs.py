"""Step 4a: PRISM drug sensitivity discovery, target matching, and Tier 1-4 ranking."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_targets import compute_group_statistics
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.drug_approval import enrich_drug_approval

logger = logging.getLogger(__name__)

_INHIBITOR_KEYWORDS = (
    "inhibitor",
    "antagonist",
    "degrader",
    "blocker",
    "suppressor",
    "inverse agonist",
    "negative allosteric",
    "antisense",
    "downregulator",
)

_AGONIST_KEYWORDS = (
    "agonist",
    "activator",
    "opener",
    "stimulator",
    "positive allosteric",
    "inducer",
)

TIER_ORDER = {
    "Tier 1": 1,
    "Tier 2a": 2,
    "Tier 2b": 3,
    "Tier 3": 4,
    "Tier 4": 5,
    "Unranked": 99,
}

FDR_FLOOR = 1e-300


def parse_target_genes(target_str: str | None) -> list[str]:
    """Split comma/semicolon/pipe-delimited target string into normalized unique symbols."""
    if target_str is None or (isinstance(target_str, float) and np.isnan(target_str)):
        return []
    text = str(target_str).strip()
    if not text or text.lower() in {"nan", "none", "unknown", "na"}:
        return []
    seen: set[str] = set()
    genes: list[str] = []
    for token in re.split(r"[,;|/]", text):
        sym = token.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            genes.append(sym)
    return genes


def check_moa_direction(moa_str: str | None) -> tuple[bool, str]:
    """Check whether MoA is loss-of-function compatible with CRISPR knockout.

    Returns (moa_direction_compatible, moa_direction_status).
    Status is one of: 'compatible', 'incompatible', 'unknown'.
    """
    if moa_str is None or (isinstance(moa_str, float) and np.isnan(moa_str)):
        return False, "unknown"
    low = str(moa_str).strip().lower()
    if not low or low in {"nan", "none", "unknown", "na"}:
        return False, "unknown"

    has_inhib = any(kw in low for kw in _INHIBITOR_KEYWORDS)
    # Remove "inverse agonist" before checking plain agonist keyword.
    low_no_inv = low.replace("inverse agonist", "")
    has_agon = any(kw in low_no_inv for kw in _AGONIST_KEYWORDS)

    if has_inhib:
        return True, "compatible"
    if has_agon:
        return False, "incompatible"
    return False, "unknown"


def match_drug_targets(
    target_str: str | None,
    priority_targets: set[str],
) -> tuple[bool, str, int]:
    """Match normalized drug targets against priority CRISPR genes (exact match)."""
    genes = parse_target_genes(target_str)
    n_targets = len(genes)
    if not genes or not priority_targets:
        return False, "", n_targets
    priority_upper = {g.strip().upper() for g in priority_targets if g}
    matched = [g for g in genes if g in priority_upper]
    return bool(matched), ", ".join(matched), n_targets


def compute_rank_score(cohens_d: pd.Series, fdr: pd.Series) -> pd.Series:
    """Compute composite ranking score: |cohens_d| * -log10(max(fdr, 1e-300))."""
    d_abs = pd.to_numeric(cohens_d, errors="coerce").abs().fillna(0.0)
    fdr_num = pd.to_numeric(fdr, errors="coerce").fillna(1.0).clip(lower=FDR_FLOOR, upper=1.0)
    return d_abs * (-np.log10(fdr_num))


def assign_tiers_and_rank(df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """Assign Tier 1 / 2a / 2b / 3 / 4 and apply deterministic 6-key ranking sort."""
    out = df.copy()
    if out.empty:
        out["is_significant_hit"] = pd.Series(dtype=bool)
        out["is_exploratory_approved"] = pd.Series(dtype=bool)
        out["tier"] = pd.Series(dtype=str)
        out["rank_score"] = pd.Series(dtype=float)
        return out

    fdr_num = pd.to_numeric(out["fdr"], errors="coerce").fillna(1.0)
    p_num = pd.to_numeric(out["p_value"], errors="coerce").fillna(1.0)
    mean_diff = pd.to_numeric(out["mean_diff"], errors="coerce").fillna(0.0)
    median_diff = pd.to_numeric(out["median_diff"], errors="coerce").fillna(0.0)

    is_pan_toxic = out["is_pan_toxic"].astype(bool)
    is_withdrawn = out["is_withdrawn"].astype(bool)
    is_approved = out["is_approved"].astype(bool)
    target_match = out["target_match"].astype(bool)
    moa_compat = out["moa_direction_compatible"].astype(bool)
    pmda_approved = out["pmda_approved"].astype(bool)
    is_oncology = out["is_oncology"].astype(bool)
    phase_norm = out["clinical_phase_norm"].astype(str)

    out["is_significant_hit"] = (
        (fdr_num < config.statistics.fdr_threshold)
        & (mean_diff <= config.statistics.prism.mean_diff_max)
        & (median_diff < 0.0)
        & (~is_pan_toxic)
        & (~is_withdrawn)
    )

    out["is_exploratory_approved"] = (
        (~out["is_significant_hit"])
        & (p_num < config.statistics.exploratory_p_threshold)
        & (mean_diff < 0.0)
        & (~is_pan_toxic)
        & (~is_withdrawn)
        & is_approved
    )

    is_topical = out["is_topical_or_non_systemic"].astype(bool)

    tiers: list[str] = []
    for i in range(len(out)):
        if not bool(out["is_significant_hit"].iloc[i]):
            tiers.append("Unranked")
        elif bool(is_approved.iloc[i]):
            if bool(is_topical.iloc[i]):
                # Non-systemic / topical / diagnostic drugs never escalate to Tier 1 or Tier 2a.
                tiers.append("Tier 2b")
            elif bool(target_match.iloc[i]) and bool(moa_compat.iloc[i]):
                tiers.append("Tier 1")
            elif bool(pmda_approved.iloc[i]) or bool(is_oncology.iloc[i]):
                tiers.append("Tier 2a")
            else:
                tiers.append("Tier 2b")
        elif phase_norm.iloc[i] in {"Phase 3", "Phase 2"}:
            tiers.append("Tier 3")
        else:
            tiers.append("Tier 4")

    out["tier"] = tiers
    out["rank_score"] = compute_rank_score(out["cohens_d"], out["fdr"])
    out["_tier_order"] = out["tier"].map(lambda t: TIER_ORDER.get(t, 99))
    out["_non_sys_order"] = out["is_topical_or_non_systemic"].astype(bool).astype(int)
    out["_name_sort"] = out["drug_name"].fillna("").astype(str).str.lower()

    # Exact deterministic 6-key sort per specification.
    out = out.sort_values(
        by=[
            "_tier_order",
            "_non_sys_order",
            "rank_score",
            "fdr",
            "mean_diff",
            "_name_sort",
        ],
        ascending=[True, True, False, True, True, True],
    ).reset_index(drop=True)
    out = out.drop(columns=["_tier_order", "_non_sys_order", "_name_sort"])
    return out


_ORDERED_DRUG_COLS = [
    "drug_name",
    "tier",
    "clinical_repurposing_status",
    "is_approved",
    "fda_approved",
    "pmda_approved",
    "fda_status",
    "pmda_status",
    "is_withdrawn",
    "is_pan_toxic",
    "is_topical_or_non_systemic",
    "is_oncology",
    "is_known_sarcoma_drug",
    "is_significant_hit",
    "is_exploratory_approved",
    "clinical_phase_raw",
    "clinical_phase_norm",
    "approval_source",
    "approved_indications",
    "indication",
    "target",
    "matched_targets",
    "n_targets",
    "target_match",
    "moa",
    "moa_direction_compatible",
    "moa_direction_status",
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
    "rank_score",
    "broad_id",
    "compound_key",
    "inchikey",
    "smiles",
    "n_aggregated_entries",
]


def analyze_drugs_for_subtype(
    prism_matrix: pd.DataFrame,
    prism_meta: pd.DataFrame,
    sarcoma_ids: list[str],
    control_ids: list[str],
    priority_targets: set[str],
    config: PipelineConfig,
    base_dir: Path,
    *,
    session: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Run PRISM analysis, enrich approval BEFORE Tier classification, and return all/approved."""
    stats_df = compute_group_statistics(
        prism_matrix,
        sarcoma_ids,
        control_ids,
        min_samples_sarcoma=config.cohort.min_samples_sarcoma,
        min_samples_control=config.cohort.min_samples_control,
        fdr_method=config.statistics.fdr_method,
    )

    if stats_df.empty:
        empty_df = pd.DataFrame(columns=_ORDERED_DRUG_COLS)
        return empty_df, empty_df.copy(), {
            "n_compounds_tested": 0,
            "n_pan_toxic": 0,
            "n_significant_hits": 0,
            "n_approved_hits": 0,
            "n_api_looked_up": 0,
            "n_cache_hits": 0,
            "n_promoted_approved": 0,
            "n_withdrawn_flagged": 0,
        }

    meta_aligned = prism_meta.copy()
    meta_aligned["compound_key"] = meta_aligned["compound_key"].astype(str)
    stats_df = stats_df.rename(columns={"feature": "compound_key"})
    stats_df["compound_key"] = stats_df["compound_key"].astype(str)

    merged = stats_df.merge(meta_aligned, on="compound_key", how="left")
    merged["drug_name"] = merged["drug_name"].fillna(merged["compound_key"]).astype(str)

    # Pan-toxicity flag based on control median floor.
    merged["is_pan_toxic"] = (
        merged["control_median"] < config.statistics.prism.control_median_min
    )

    # Target matching with selectivity metadata & MoA direction compatibility.
    tm_flags: list[bool] = []
    tm_matched: list[str] = []
    tm_counts: list[int] = []
    moa_compat_list: list[bool] = []
    moa_status_list: list[str] = []
    for _, row in merged.iterrows():
        matched, matched_str, n_t = match_drug_targets(row.get("target"), priority_targets)
        compat, status = check_moa_direction(row.get("moa"))
        tm_flags.append(matched)
        tm_matched.append(matched_str)
        tm_counts.append(n_t)
        moa_compat_list.append(compat)
        moa_status_list.append(status)

    merged["target_match"] = tm_flags
    merged["matched_targets"] = tm_matched
    merged["n_targets"] = tm_counts
    merged["moa_direction_compatible"] = moa_compat_list
    merged["moa_direction_status"] = moa_status_list

    # Enrich FDA / PMDA approval status BEFORE Tier classification.
    enriched, approval_stats = enrich_drug_approval(
        merged,
        config,
        base_dir,
        session=session,
    )

    # Assign Tier 1 / 2a / 2b / 3 / 4 and apply deterministic ranking sort.
    ranked = assign_tiers_and_rank(enriched, config)

    for col in _ORDERED_DRUG_COLS:
        if col not in ranked.columns:
            ranked[col] = ""
    ranked = ranked[_ORDERED_DRUG_COLS]

    approved = ranked[ranked["tier"].isin(["Tier 1", "Tier 2a", "Tier 2b"])].reset_index(drop=True)

    meta = {
        "n_compounds_tested": int(len(ranked)),
        "n_pan_toxic": int(ranked["is_pan_toxic"].sum()),
        "n_significant_hits": int(ranked["is_significant_hit"].sum()),
        "n_approved_hits": int(len(approved)),
        **approval_stats,
    }
    return ranked, approved, meta


def _load_priority_targets(results_dir: Path, subtype_slug: str) -> set[str]:
    """Load priority CRISPR targets for the matching subtype, falling back to pan_sarcoma."""
    candidates = [results_dir / f"target_genes_{subtype_slug}.csv"]
    if subtype_slug != "pan_sarcoma":
        candidates.append(results_dir / "target_genes_pan_sarcoma.csv")
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            if "is_priority_target" in df.columns and "gene_symbol" in df.columns:
                hits = df.loc[df["is_priority_target"].astype(bool), "gene_symbol"]
                return {str(g).strip().upper() for g in hits.dropna()}
            return set()
    return set()


def run_analyze_drugs(
    config: PipelineConfig,
    base_dir: Path,
    *,
    session: Any = None,
) -> dict[str, dict[str, int]]:
    """Run Step 4 drug discovery for all valid PRISM sarcoma subtypes."""
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((proc_dir / "preprocess_summary.json").read_text(encoding="utf-8"))
    prism_matrix = pd.read_csv(proc_dir / "prism_matrix.csv", index_col=0)
    prism_matrix.index = prism_matrix.index.astype(str)
    prism_meta = pd.read_csv(proc_dir / "prism_meta.csv")

    prism_cohort = summary["cohorts"]["prism"]
    control_ids = prism_cohort["control_ids"]
    subtypes = prism_cohort["subtypes"]

    audit: dict[str, dict[str, int]] = {}
    for slug, info in subtypes.items():
        priority_targets = _load_priority_targets(results_dir, slug)
        all_df, approved_df, meta = analyze_drugs_for_subtype(
            prism_matrix,
            prism_meta,
            info["model_ids"],
            control_ids,
            priority_targets,
            config,
            base_dir,
            session=session,
        )
        all_path = results_dir / f"drug_candidates_all_{slug}.csv"
        app_path = results_dir / f"drug_candidates_approved_{slug}.csv"
        all_df.to_csv(all_path, index=False)
        approved_df.to_csv(app_path, index=False)
        audit[slug] = meta
        logger.info(
            "Drugs [%s]: tested=%d, sig=%d, approved=%d, pan_toxic=%d, withdrawn=%d",
            slug,
            meta["n_compounds_tested"],
            meta["n_significant_hits"],
            meta["n_approved_hits"],
            meta["n_pan_toxic"],
            meta["n_withdrawn_flagged"],
        )
    (proc_dir / "drug_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit
