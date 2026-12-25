"""Unit tests for Step 4j reproducible sensitivity analyses."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_confounders import build_model_covariates
from sarcoma_drug_discovery.analyze_sensitivity import (
    GPX4_EXCL_COLS,
    OSTEO_QC_COLS,
    OVERLAP_COLS,
    SLFN11_COLS,
    compute_gpx4_ewing_excluded,
    compute_osteosarcoma_qc_excluded,
    compute_primary_secondary_overlap,
    compute_slfn11_stratified,
    run_analyze_sensitivity,
)
from sarcoma_drug_discovery.config import load_config


def test_primary_secondary_overlap_exact_counts() -> None:
    cohorts_prism = {
        "subtypes": {
            "ewing_sarcoma": {"model_ids": ["EW1", "EW2", "EW3"]},
            "pan_sarcoma": {"model_ids": ["EW1", "EW2", "EW3", "OS1", "OS2"]},
        }
    }
    prism_matrix = pd.DataFrame(
        {"CK1": [-1.2, -1.0, np.nan, -0.2, -0.1]},
        index=["EW1", "EW2", "EW3", "OS1", "OS2"],
    )
    prism_meta = pd.DataFrame(
        [{"compound_key": "CK1", "drug_name": "TRIFLURIDINE"}]
    )
    sec_raw = pd.DataFrame(
        [
            {"name": "trifluridine", "depmap_id": "EW1", "auc": 0.4},
            {"name": "TRIFLURIDINE", "depmap_id": "EW2", "auc": 0.5},
            {"name": "trifluridine", "depmap_id": "EW3", "auc": 0.6},
            {"name": "trifluridine", "depmap_id": "OS1", "auc": 0.8},
            {"name": "trifluridine", "depmap_id": "OS2", "auc": np.nan},
        ]
    )
    sec_summary = {
        "ewing_sarcoma": pd.DataFrame(
            [
                {
                    "drug_name": "trifluridine",
                    "sec_n_sarcoma": 3,
                    "sec_auc_diff": -0.09,
                    "sec_auc_p_value": 0.021,
                    "sec_auc_mwu_p": 0.032,
                    "sec_auc_fdr": 0.188,
                    "sec_ic50_sarcoma_median_uM": 0.21,
                    "sec_validated": False,
                    "sec_fdr_validated": False,
                }
            ]
        )
    }

    out = compute_primary_secondary_overlap(
        ["TRIFLURIDINE"], cohorts_prism, prism_matrix, prism_meta, sec_raw, sec_summary
    )
    assert list(out.columns) == OVERLAP_COLS
    ew = out[out["cohort"] == "ewing_sarcoma"].iloc[0]
    assert int(ew["n_primary"]) == 2
    assert int(ew["n_secondary"]) == 3
    assert int(ew["n_overlap"]) == 2
    assert np.isclose(float(ew["overlap_rate_of_secondary"]), 2.0 / 3.0)
    assert np.isclose(float(ew["sec_auc_p_value"]), 0.021)
    assert np.isclose(float(ew["sec_auc_mwu_p"]), 0.032)
    assert np.isclose(float(ew["sec_auc_fdr"]), 0.188)

    pan = out[out["cohort"] == "pan_sarcoma"].iloc[0]
    assert int(pan["n_primary"]) == 4
    assert int(pan["n_secondary"]) == 4
    assert int(pan["n_overlap"]) == 3
    assert np.isclose(float(pan["overlap_rate_of_secondary"]), 0.75)


def test_slfn11_stratified_detects_subtype_confounding() -> None:
    ew_ids = [f"EW{i}" for i in range(10)]
    non_ids = [f"OS{i}" for i in range(10)]
    all_ids = ew_ids + non_ids

    # Ewing has high SLFN11 & high drug sensitivity; non-Ewing has low SLFN11 & low sensitivity.
    # Symmetric values yield strictly zero within-subtype correlation -> pure subtype confounding.
    offsets = np.linspace(-0.5, 0.5, 10)
    sym_y = np.array([0.2, -0.2, 0.1, -0.1, 0.05, -0.05, 0.15, -0.15, 0.08, -0.08])
    slfn = np.concatenate([6.5 + offsets, 1.5 + offsets])
    prism = np.concatenate([-2.0 + sym_y, -0.3 + sym_y])

    expr_sym = pd.DataFrame({"SLFN11": slfn}, index=all_ids)
    prism_matrix = pd.DataFrame({"CK_TRI": prism}, index=all_ids)
    prism_meta = pd.DataFrame([{"compound_key": "CK_TRI", "drug_name": "TRIFLURIDINE"}])
    model_df = pd.DataFrame(
        {
            "ModelID": all_ids,
            "OncotreePrimaryDisease": ["Ewing Sarcoma"] * 10 + ["Osteosarcoma"] * 10,
        }
    )
    pan_drugs = pd.DataFrame(
        [{"drug_name": "TRIFLURIDINE", "is_topical_or_non_systemic": True, "is_approved": True}]
    )

    out = compute_slfn11_stratified(
        ["TRIFLURIDINE"], all_ids, prism_matrix, prism_meta, expr_sym, model_df, pd.DataFrame(), pan_drugs
    )
    assert list(out.columns) == SLFN11_COLS
    r = out.iloc[0]
    assert int(r["n_all"]) == 20
    assert float(r["spearman_rho_all"]) < -0.6
    assert float(r["spearman_p_all"]) < 0.01
    # Within subtype & adjusted p-values should NOT be significant
    assert float(r["spearman_p_ewing"]) > 0.1
    assert float(r["subtype_adj_p"]) > 0.1
    assert bool(r["in_biomarker_csv"]) is False
    assert r["biomarker_csv_note"] == "excluded_non_systemic_route_filter"
    assert "targeted_drug_panel_BH_FDR" in str(r["fdr_scope"])


def test_gpx4_ewing_excluded_ci_hc3_and_panel_fdr() -> None:
    rng = np.random.default_rng(7)
    cfg = load_config("config.yaml")
    ew_ids = [f"EW{i}" for i in range(6)]
    os_ids = [f"OS{i}" for i in range(8)]
    rms_ids = [f"RM{i}" for i in range(6)]
    ctrl_ids = [f"CT{i}" for i in range(30)]
    all_ids = ew_ids + os_ids + rms_ids + ctrl_ids

    gpx4 = np.concatenate(
        [
            rng.normal(-1.6, 0.15, size=6),
            rng.normal(-1.1, 0.15, size=8),
            rng.normal(-0.85, 0.15, size=6),
            rng.normal(-0.75, 0.15, size=30),
        ]
    )
    pstk = np.concatenate(
        [
            rng.normal(-0.8, 0.1, size=6),
            rng.normal(-0.75, 0.1, size=8),
            rng.normal(-0.65, 0.1, size=6),
            rng.normal(-0.4, 0.1, size=30),
        ]
    )
    crispr_matrix = pd.DataFrame(
        {"GPX4 (2879)": gpx4, "PSTK (118672)": pstk},
        index=all_ids,
    )
    cohorts_crispr = {
        "control_ids": ctrl_ids,
        "subtypes": {
            "pan_sarcoma": {"model_ids": ew_ids + os_ids + rms_ids},
            "ewing_sarcoma": {"model_ids": ew_ids},
            "osteosarcoma": {"model_ids": os_ids},
            "rhabdomyosarcoma": {"model_ids": rms_ids},
        },
    }
    model_df = pd.DataFrame(
        {
            "ModelID": all_ids,
            "GrowthPattern": ["Adherent"] * len(all_ids),
            "AgeCategory": ["Pediatric"] * 10 + ["Adult"] * (len(all_ids) - 10),
            "Sex": (["Male", "Female"] * (len(all_ids) // 2)),
        }
    )
    prolif = pd.Series(rng.normal(0.0, 0.5, size=len(all_ids)), index=all_ids)
    cov = build_model_covariates(model_df, all_ids, prolif)

    out = compute_gpx4_ewing_excluded(
        crispr_matrix, cohorts_crispr, cov, cfg, genes=("GPX4", "PSTK")
    )
    assert list(out.columns) == GPX4_EXCL_COLS
    assert len(out) == 2
    g = out[out["gene_symbol"] == "GPX4"].iloc[0]
    assert float(g["no_ewing_ci95_low"]) <= float(g["no_ewing_mean_diff"]) <= float(g["no_ewing_ci95_high"])
    assert float(g["no_ewing_mean_diff"]) < 0
    assert float(g["no_ewing_panel_bh_fdr_welch"]) >= float(g["no_ewing_welch_p"]) - 1e-12
    assert float(g["no_ewing_panel_bh_fdr_hc3_full"]) >= float(g["no_ewing_full_adj_p"]) - 1e-12
    assert "k=2" in str(g["fdr_scope"])
    assert float(g["mean_ewing"]) < float(g["mean_rms"])


def test_osteosarcoma_qc_excluded_shifts_ss18_mean() -> None:
    os_ids = ["OS_BAD", "OS1", "OS2", "OS3", "OS4"]
    ctrl_ids = ["C1", "C2", "C3", "C4", "C5"]
    crispr_matrix = pd.DataFrame(
        {
            "SS18 (6760)": [-0.9, 0.15, 0.20, 0.18, 0.22, 0.10, 0.12, 0.15, 0.11, 0.14],
            "PSTK (118672)": [-0.8, -0.82, -0.78, -0.79, -0.81, -0.45, -0.42, -0.46, -0.44, -0.43],
        },
        index=os_ids + ctrl_ids,
    )
    cohorts_crispr = {
        "control_ids": ctrl_ids,
        "subtypes": {"osteosarcoma": {"model_ids": os_ids}},
    }
    fusion_cat = pd.DataFrame(
        [
            {
                "ModelID": "OS_BAD",
                "OncotreePrimaryDisease": "Osteosarcoma",
                "concordance_flag": "Discordant (Lineage Mismatch: SS18::SSX in Osteosarcoma)",
            },
            {
                "ModelID": "OS1",
                "OncotreePrimaryDisease": "Osteosarcoma",
                "concordance_flag": "Not Applicable / No Canonical Fusion",
            },
        ]
    )

    out = compute_osteosarcoma_qc_excluded(
        crispr_matrix, cohorts_crispr, fusion_cat, genes=("SS18", "PSTK")
    )
    assert list(out.columns) == OSTEO_QC_COLS
    ss18 = out[out["gene_symbol"] == "SS18"].iloc[0]
    assert ss18["excluded_model_ids"] == "OS_BAD"
    assert int(ss18["n_all"]) == 5
    assert int(ss18["n_excl"]) == 4
    assert float(ss18["mean_excl"]) > float(ss18["mean_all"])
    assert float(ss18["delta_mean"]) > 0.15


def test_run_analyze_sensitivity_missing_optional_inputs_safe(tmp_path) -> None:
    cfg = load_config("config.yaml")
    proc = tmp_path / "data" / "processed"
    raw = tmp_path / "data" / "raw"
    proc.mkdir(parents=True)
    raw.mkdir(parents=True)
    summary = {
        "cohorts": {
            "crispr": {"control_ids": [], "subtypes": {}},
            "prism": {"control_ids": [], "subtypes": {}},
        }
    }
    (proc / "preprocess_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    audit = run_analyze_sensitivity(cfg, tmp_path)
    assert audit["enabled"] is True
    assert audit["n_overlap_rows"] == 0
    assert audit["n_slfn11_rows"] == 0
    assert audit["n_gpx4_excl_rows"] == 0
    assert audit["n_osteo_qc_rows"] == 0
    for fname in audit["output_files"].values():
        p = tmp_path / "results" / fname
        assert p.exists() and p.stat().st_size > 0
