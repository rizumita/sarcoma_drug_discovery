"""Unit tests for Step 4a target matching, MoA directionality, and Tier 1-4 ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_drugs import (
    assign_tiers_and_rank,
    check_moa_direction,
    compute_rank_score,
    match_drug_targets,
)
from tests.conftest import build_test_config


def test_moa_direction_check() -> None:
    assert check_moa_direction("CDK4/6 inhibitor") == (True, "compatible")
    assert check_moa_direction("MDM2 antagonist") == (True, "compatible")
    assert check_moa_direction("PROTAC degrader") == (True, "compatible")
    assert check_moa_direction("inverse agonist") == (True, "compatible")
    assert check_moa_direction("PPAR agonist") == (False, "incompatible")
    assert check_moa_direction("channel activator") == (False, "incompatible")
    assert check_moa_direction("") == (False, "unknown")


def test_match_drug_targets_selectivity_metadata() -> None:
    matched, matched_str, n_targets = match_drug_targets("cdk4, CDK6, FLT3", {"CDK4", "MDM2"})
    assert matched is True
    assert matched_str == "CDK4"
    assert n_targets == 3

    matched2, matched_str2, n_targets2 = match_drug_targets("EGFR, VEGFR2", {"CDK4"})
    assert matched2 is False
    assert matched_str2 == ""
    assert n_targets2 == 2


def test_tier_classification_and_deterministic_sort() -> None:
    df = pd.DataFrame(
        [
            # Tier 4
            _drug_row("d_t4", fdr=0.01, cohens_d=-2.0, mean_diff=-1.0, phase="Phase 1", approved=False),
            # Tier 3
            _drug_row("d_t3", fdr=0.01, cohens_d=-2.0, mean_diff=-1.0, phase="Phase 2", approved=False),
            # Tier 2b
            _drug_row("d_t2b", fdr=0.01, cohens_d=-2.0, mean_diff=-1.0, phase="Approved", approved=True),
            # Tier 2a (oncology)
            _drug_row("d_t2a_onc", fdr=0.01, cohens_d=-1.5, mean_diff=-1.0, phase="Approved", approved=True, is_onc=True),
            # Tier 2a (PMDA, higher rank_score -> above d_t2a_onc)
            _drug_row("d_t2a_pmda", fdr=0.001, cohens_d=-2.5, mean_diff=-1.2, phase="Approved", approved=True, pmda=True),
            # Tier 2a (topical -> pushed below systemic drugs in same tier)
            _drug_row("d_t2a_topical", fdr=1e-10, cohens_d=-5.0, mean_diff=-2.0, phase="Approved", approved=True, pmda=True, non_sys=True),
            # Tier 1 (approved + target_match + moa compatible)
            _drug_row("d_t1", fdr=0.02, cohens_d=-1.2, mean_diff=-0.9, phase="Approved", approved=True, tm=True, moa_c=True),
            # Approved + target_match BUT agonist (moa incompatible) -> Tier 2b
            _drug_row("d_agon_t2b", fdr=0.005, cohens_d=-2.5, mean_diff=-1.5, phase="Approved", approved=True, tm=True, moa_c=False),
            # Withdrawn -> Unranked
            _drug_row("d_withdrawn", fdr=1e-6, cohens_d=-4.0, mean_diff=-2.0, phase="Withdrawn", approved=False, withdrawn=True),
            # Pan-toxic -> Unranked
            _drug_row("d_pantox", fdr=1e-6, cohens_d=-4.0, mean_diff=-2.0, phase="Approved", approved=True, pantox=True),
            # Exploratory approved (FDR >= 0.05 but p < 0.05) -> Unranked + exploratory flag
            _drug_row("d_expl", fdr=0.12, p_value=0.01, cohens_d=-0.8, mean_diff=-0.4, phase="Approved", approved=True),
        ]
    )
    cfg = build_test_config()
    ranked = assign_tiers_and_rank(df, cfg)

    tier_map = dict(zip(ranked["drug_name"], ranked["tier"]))
    assert tier_map["d_t1"] == "Tier 1"
    assert tier_map["d_t2a_pmda"] == "Tier 2a"
    assert tier_map["d_t2a_onc"] == "Tier 2a"
    # Non-systemic / topical drugs never escalate to Tier 1 / Tier 2a -> Tier 2b bottom.
    assert tier_map["d_t2a_topical"] == "Tier 2b"
    assert tier_map["d_t2b"] == "Tier 2b"
    assert tier_map["d_agon_t2b"] == "Tier 2b"
    assert tier_map["d_t3"] == "Tier 3"
    assert tier_map["d_t4"] == "Tier 4"
    assert tier_map["d_withdrawn"] == "Unranked"
    assert tier_map["d_pantox"] == "Unranked"
    assert tier_map["d_expl"] == "Unranked"

    expl_row = ranked[ranked["drug_name"] == "d_expl"].iloc[0]
    assert bool(expl_row["is_exploratory_approved"]) is True

    # Verify exact sort order
    expected_prefix = [
        "d_t1",
        "d_t2a_pmda",
        "d_t2a_onc",
        "d_agon_t2b",
        "d_t2b",
        "d_t2a_topical",
        "d_t3",
        "d_t4",
    ]
    assert ranked["drug_name"].tolist()[: len(expected_prefix)] == expected_prefix


def test_rank_score_clips_zero_fdr() -> None:
    scores = compute_rank_score(pd.Series([-2.0, -1.0]), pd.Series([0.0, 1e-320]))
    assert np.all(np.isfinite(scores))
    assert np.isclose(scores.iloc[0], 600.0)
    assert np.isclose(scores.iloc[1], 300.0)


def _drug_row(
    name: str,
    *,
    fdr: float,
    p_value: float | None = None,
    cohens_d: float,
    mean_diff: float,
    phase: str,
    approved: bool,
    tm: bool = False,
    moa_c: bool = False,
    pmda: bool = False,
    is_onc: bool = False,
    non_sys: bool = False,
    withdrawn: bool = False,
    pantox: bool = False,
) -> dict:
    return {
        "drug_name": name,
        "fdr": fdr,
        "p_value": p_value if p_value is not None else fdr / 2.0,
        "cohens_d": cohens_d,
        "mean_diff": mean_diff,
        "median_diff": mean_diff,
        "clinical_phase_norm": phase,
        "is_approved": approved,
        "target_match": tm,
        "moa_direction_compatible": moa_c,
        "pmda_approved": pmda,
        "is_oncology": is_onc,
        "is_topical_or_non_systemic": non_sys,
        "is_withdrawn": withdrawn,
        "is_pan_toxic": pantox,
    }
