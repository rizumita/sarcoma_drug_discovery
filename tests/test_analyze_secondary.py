"""Unit tests for Phase 2 PRISM Secondary Screen (AUC / IC50) integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_secondary import (
    enrich_primary_with_secondary,
    load_secondary_dose_response,
    run_analyze_secondary,
    summarize_secondary_for_subtype,
)
from tests.conftest import build_test_config


def test_load_secondary_prefers_mts010_filters_str_and_right_censors(tmp_path: Path) -> None:
    csv_path = tmp_path / "secondary.csv"
    pd.DataFrame(
        [
            # HTS002 and MTS010 for same (drugA, ACH-1) -> MTS010 MUST win
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-1",
                "screen_id": "HTS002",
                "lower_limit": 0.1,
                "r2": 0.9,
                "auc": 0.8,
                "ic50": 5.0,
                "name": "drugA",
                "passed_str_profiling": True,
            },
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-1",
                "screen_id": "MTS010",
                "lower_limit": 0.05,
                "r2": 0.95,
                "auc": 0.3,
                "ic50": 0.25,
                "name": "drugA",
                "passed_str_profiling": True,
            },
            # Failed STR profiling -> MUST be dropped
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-BAD",
                "screen_id": "HTS002",
                "lower_limit": 0.1,
                "r2": 0.8,
                "auc": 0.2,
                "ic50": 0.1,
                "name": "drugA",
                "passed_str_profiling": False,
            },
            # Resistant curve: ic50=NaN, lower_limit >= 0.5 -> right-censored at 10.0 uM
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-RES",
                "screen_id": "HTS002",
                "lower_limit": 0.85,
                "r2": 0.1,
                "auc": 0.95,
                "ic50": np.nan,
                "name": "drugA",
                "passed_str_profiling": True,
            },
        ]
    ).to_csv(csv_path, index=False)

    cfg = build_test_config()
    sec = load_secondary_dose_response(csv_path, cfg)

    assert "ACH-BAD" not in set(sec["depmap_id"])
    r1 = sec[sec["depmap_id"] == "ACH-1"].iloc[0]
    assert np.isclose(r1["auc"], 0.3)
    assert np.isclose(r1["ic50_censored_uM"], 0.25)
    assert bool(r1["is_ic50_reached"]) is True

    rr = sec[sec["depmap_id"] == "ACH-RES"].iloc[0]
    assert np.isclose(rr["ic50_censored_uM"], 10.0)
    assert bool(rr["is_ic50_reached"]) is False


def test_summarize_secondary_and_idempotent_primary_merge() -> None:
    rng = np.random.default_rng(11)
    s_ids = [f"S{i}" for i in range(4)]
    c_ids = [f"C{i}" for i in range(15)]

    rows = []
    # Active sarcoma-selective drug: olaparib
    for mid in s_ids:
        rows.append(
            {
                "canon_name": "olaparib",
                "drug_name_norm": "olaparib",
                "broad_core_id": "BRD-K02113016",
                "drug_name": "olaparib",
                "depmap_id": mid,
                "auc": float(rng.normal(0.35, 0.04)),
                "ic50_censored_uM": float(rng.normal(0.4, 0.05)),
                "is_ic50_reached": True,
                "r2": 0.92,
            }
        )
    for mid in c_ids:
        rows.append(
            {
                "canon_name": "olaparib",
                "drug_name_norm": "olaparib",
                "broad_core_id": "BRD-K02113016",
                "drug_name": "olaparib",
                "depmap_id": mid,
                "auc": float(rng.normal(0.88, 0.05)),
                "ic50_censored_uM": 10.0,
                "is_ic50_reached": False,
                "r2": 0.4,
            }
        )
    # Inactive drug (all right-censored at 10 uM)
    for mid in s_ids + c_ids:
        rows.append(
            {
                "canon_name": "inactive",
                "drug_name_norm": "inactive",
                "broad_core_id": "BRD-K99999999",
                "drug_name": "inactive",
                "depmap_id": mid,
                "auc": 0.95,
                "ic50_censored_uM": 10.0,
                "is_ic50_reached": False,
                "r2": 0.05,
            }
        )

    sec_df = pd.DataFrame(rows)
    cfg = build_test_config()
    summary = summarize_secondary_for_subtype(sec_df, s_ids, c_ids, cfg)

    ola = summary[summary["canon_name"] == "olaparib"].iloc[0]
    assert bool(ola["sec_validated"]) is True
    assert ola["sec_potency_tier"] == "Moderate (0.1-1 uM)"
    assert ola["sec_ic50_fold_selectivity"] > 10.0
    assert np.isclose(ola["sec_frac_sub_uM"], 1.0)

    ina = summary[summary["canon_name"] == "inactive"].iloc[0]
    assert bool(ina["sec_validated"]) is False
    assert ina["sec_potency_tier"] == "Inactive (>10 uM)"

    # Merge onto primary twice -> must be idempotent (no duplicate sec_* columns)
    primary = pd.DataFrame(
        [
            {"drug_name": "OLAPARIB", "broad_id": "BRD-K02113016-001-15-4", "fdr": 0.02},
            {"drug_name": "UNMEASURED", "broad_id": "BRD-K00000001-001-01-1", "fdr": 0.03},
        ]
    )
    m1 = enrich_primary_with_secondary(primary, summary)
    m2 = enrich_primary_with_secondary(m1, summary)
    assert list(m1.columns) == list(m2.columns)
    assert bool(m2.loc[m2["drug_name"] == "OLAPARIB", "sec_validated"].iloc[0]) is True
    assert pd.isna(m2.loc[m2["drug_name"] == "UNMEASURED", "sec_n_sarcoma"].iloc[0])


def test_run_analyze_secondary_skips_when_unconfigured(tmp_path: Path) -> None:
    cfg = build_test_config()
    assert run_analyze_secondary(cfg, tmp_path) == {}
