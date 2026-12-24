"""Unit tests for Phase 2 PRISM Secondary Screen (AUC / IC50) integration."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_secondary import (
    build_secondary_cohorts,
    enrich_primary_with_secondary,
    load_secondary_dose_response,
    run_analyze_secondary,
    summarize_secondary_for_subtype,
)
from tests.conftest import build_test_config


def test_load_secondary_prefers_mts010_clips_auc_and_censors_both_sides(tmp_path: Path) -> None:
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
            # Resistant curve: ic50=NaN, lower_limit >= 0.5 -> right-censored at 10.0 uM; AUC clipped at 1.5
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-RES",
                "screen_id": "HTS002",
                "lower_limit": 0.85,
                "r2": 0.1,
                "auc": 2.4,
                "ic50": np.nan,
                "name": "drugA",
                "passed_str_profiling": True,
            },
            # Ultra-low extrapolated IC50 -> left-censored at 0.00061 uM
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-LOW",
                "screen_id": "HTS002",
                "lower_limit": 0.01,
                "r2": 0.7,
                "auc": 0.12,
                "ic50": 0.000014,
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
    assert r1["screen_id"] == "MTS010"
    assert bool(r1["is_ic50_reached"]) is True

    rr = sec[sec["depmap_id"] == "ACH-RES"].iloc[0]
    assert np.isclose(rr["ic50_censored_uM"], 10.0)
    assert np.isclose(rr["auc"], 1.5)
    assert bool(rr["is_ic50_reached"]) is False

    rl = sec[sec["depmap_id"] == "ACH-LOW"].iloc[0]
    assert np.isclose(rl["ic50_censored_uM"], 0.00061)
    assert bool(rl["is_ic50_reached"]) is True


def test_load_secondary_censors_inverted_slope_curves(tmp_path: Path) -> None:
    csv_path = tmp_path / "secondary_inv.csv"
    pd.DataFrame(
        [
            # Inverted upward-sloping curve (slope = -5.089) with spurious sub-nM IC50
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-INV",
                "screen_id": "HTS002",
                "lower_limit": 0.495,
                "slope": -5.089,
                "r2": 0.76,
                "auc": 0.78,
                "ic50": 0.000832,
                "name": "methotrexate",
                "passed_str_profiling": True,
            },
            # Normal decreasing curve (slope = +1.34)
            {
                "broad_id": "BRD-K11111111-001-01-1",
                "depmap_id": "ACH-OK",
                "screen_id": "HTS002",
                "lower_limit": 0.07,
                "slope": 1.34,
                "r2": 0.84,
                "auc": 0.66,
                "ic50": 0.341,
                "name": "methotrexate",
                "passed_str_profiling": True,
            },
        ]
    ).to_csv(csv_path, index=False)

    cfg = build_test_config()
    sec = load_secondary_dose_response(csv_path, cfg).set_index("depmap_id")
    assert bool(sec.loc["ACH-INV", "is_ic50_reached"]) is False
    assert np.isclose(sec.loc["ACH-INV", "ic50_censored_uM"], 10.0)
    assert bool(sec.loc["ACH-OK", "is_ic50_reached"]) is True
    assert np.isclose(sec.loc["ACH-OK", "ic50_censored_uM"], 0.341)


def test_summarize_secondary_r2_filter_fdr_separation_and_no_runtime_warning() -> None:
    rng = np.random.default_rng(11)
    s_ids = [f"S{i}" for i in range(4)]
    c_ids = [f"C{i}" for i in range(15)]

    rows = []
    # High-quality sarcoma-selective drug: olaparib (r2=0.92, mixed screens)
    for i, mid in enumerate(s_ids):
        rows.append(
            {
                "canon_name": "olaparib",
                "drug_name_norm": "olaparib",
                "broad_core_id": "BRD-K02113016",
                "drug_name": "olaparib",
                "depmap_id": mid,
                "screen_id": "MTS010" if i < 2 else "HTS002",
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
                "screen_id": "HTS002",
                "auc": float(rng.normal(0.88, 0.05)),
                "ic50_censored_uM": 10.0,
                "is_ic50_reached": False,
                "r2": 0.4,
            }
        )
    # Poor curve-fit drug (r2 = 0.15 < 0.3) -> MUST fail sec_validated!
    for mid in s_ids:
        rows.append(
            {
                "canon_name": "badfit",
                "drug_name_norm": "badfit",
                "broad_core_id": "BRD-K22222222",
                "drug_name": "badfit",
                "depmap_id": mid,
                "screen_id": "HTS002",
                "auc": float(rng.normal(0.65, 0.02)),
                "ic50_censored_uM": 1.2,
                "is_ic50_reached": True,
                "r2": 0.15,
            }
        )
    for mid in c_ids:
        rows.append(
            {
                "canon_name": "badfit",
                "drug_name_norm": "badfit",
                "broad_core_id": "BRD-K22222222",
                "drug_name": "badfit",
                "depmap_id": mid,
                "screen_id": "HTS002",
                "auc": float(rng.normal(0.90, 0.02)),
                "ic50_censored_uM": 5.0,
                "is_ic50_reached": True,
                "r2": 0.2,
            }
        )
    # Nearly-constant inactive drug (triggers SciPy catastrophic cancellation if unguarded)
    for mid in s_ids + c_ids:
        rows.append(
            {
                "canon_name": "inactive",
                "drug_name_norm": "inactive",
                "broad_core_id": "BRD-K99999999",
                "drug_name": "inactive",
                "depmap_id": mid,
                "screen_id": "HTS002",
                "auc": 0.95,
                "ic50_censored_uM": 10.0,
                "is_ic50_reached": False,
                "r2": 0.05,
            }
        )

    sec_df = pd.DataFrame(rows)
    cfg = build_test_config()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        summary = summarize_secondary_for_subtype(sec_df, s_ids, c_ids, cfg)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    ola = summary[summary["canon_name"] == "olaparib"].iloc[0]
    assert bool(ola["sec_validated"]) is True
    assert bool(ola["sec_fdr_validated"]) is True
    assert ola["sec_screens_used"] == "HTS002+MTS010"
    assert ola["sec_potency_tier"] == "Moderate (0.1-1 uM)"
    assert ola["sec_ic50_fold_selectivity"] > 10.0
    assert np.isclose(ola["sec_frac_sub_uM"], 1.0)

    badfit = summary[summary["canon_name"] == "badfit"].iloc[0]
    assert bool(badfit["sec_validated"]) is False
    assert bool(badfit["sec_fdr_validated"]) is False

    ina = summary[summary["canon_name"] == "inactive"].iloc[0]
    assert bool(ina["sec_validated"]) is False
    assert ina["sec_potency_tier"] == "Inactive (>10 uM)"

    # Merge onto primary twice -> idempotent (no duplicate sec_* columns)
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


def test_build_secondary_cohorts_preserves_dropped_counts() -> None:
    model_df = pd.DataFrame(
        [
            {"ModelID": "RMS1", "PatientID": "P1", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "RMS"},
            {"ModelID": "RMS2", "PatientID": "P2", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "RMS"},
            {"ModelID": "EW1", "PatientID": "P3", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Ewing Sarcoma", "OncotreeSubtype": "ES"},
            {"ModelID": "EW2", "PatientID": "P4", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Ewing Sarcoma", "OncotreeSubtype": "ES"},
            {"ModelID": "EW3", "PatientID": "P5", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Ewing Sarcoma", "OncotreeSubtype": "ES"},
            {"ModelID": "CT1", "PatientID": "P6", "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "LUAD", "OncotreeSubtype": "LUAD"},
        ]
    )
    cfg = build_test_config()
    cohorts = build_secondary_cohorts(model_df, set(model_df["ModelID"]), cfg)
    assert "ewing_sarcoma" in cohorts["subtypes"]
    assert "rhabdomyosarcoma" not in cohorts["subtypes"]
    assert cohorts["dropped_subtypes"]["rhabdomyosarcoma"]["n_sarcoma"] == 2


def test_run_analyze_secondary_skips_when_unconfigured(tmp_path: Path) -> None:
    cfg = build_test_config()
    assert run_analyze_secondary(cfg, tmp_path) == {}
