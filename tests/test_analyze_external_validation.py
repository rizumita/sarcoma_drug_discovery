"""Unit tests for Phase 3A independent external validation (CTRP v2 & GDSC)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_external_validation import (
    classify_external_cohorts,
    evaluate_external_dataset,
    load_ctrp_v2_table,
    map_external_to_depmap,
    run_analyze_external_validation,
)
from sarcoma_drug_discovery.config import load_config


def test_load_ctrp_csv_converts_aac_polarity(tmp_path) -> None:
    p = tmp_path / "ctrp.csv"
    pd.DataFrame(
        [
            {"cell_line": "A673", "drug_name": "1S,3R-RSL-3", "aac": 0.85},
            {"cell_line": "TC71", "drug_name": "ML210", "aac": 0.60},
        ]
    ).to_csv(p, index=False)

    df, meta = load_ctrp_v2_table(p)
    assert meta["polarity_conversion"] == "auc = 1.0 - aac"
    assert np.isclose(df.loc[df["drug_name"] == "RSL3", "auc"].iloc[0], 0.15)
    assert np.isclose(df.loc[df["drug_name"] == "ML210", "auc"].iloc[0], 0.40)


def test_map_external_to_depmap_priority_and_dedup() -> None:
    cfg = load_config("config.yaml")
    model_df = pd.DataFrame(
        [
            {
                "ModelID": "ACH-1",
                "PatientID": "PT1",
                "SangerModelID": "SIDM001",
                "COSMICID": 1001,
                "RRID": "CVCL_0001",
                "StrippedCellLineName": "A673",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
            },
            {
                "ModelID": "ACH-2",
                "PatientID": "PT1",
                "SangerModelID": "SIDM002",
                "COSMICID": 1002,
                "RRID": "CVCL_0002",
                "StrippedCellLineName": "A673DUP",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
            },
            {
                "ModelID": "ACH-3",
                "PatientID": "PT2",
                "SangerModelID": "SIDM003",
                "COSMICID": 1003,
                "RRID": "CVCL_0003",
                "StrippedCellLineName": "U2OS",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Osteosarcoma",
            },
        ]
    )
    gdsc_df = pd.DataFrame(
        [
            {"sanger_model_id": "SIDM001", "cosmic_id": 9999, "cell_line_name": "WRONG", "drug_name": "TALAZOPARIB", "source_drug_name": "Talazoparib", "auc": 0.3, "ic50_uM": 0.1},
            {"sanger_model_id": "", "cosmic_id": 1003, "cell_line_name": "OTHER", "drug_name": "TALAZOPARIB", "source_drug_name": "Talazoparib", "auc": 0.7, "ic50_uM": 2.0},
            {"sanger_model_id": "", "cosmic_id": np.nan, "cell_line_name": "a-673 dup", "drug_name": "TALAZOPARIB", "source_drug_name": "Talazoparib", "auc": 0.4, "ic50_uM": 0.2},
        ]
    )
    mapped = map_external_to_depmap(gdsc_df, model_df, mode="gdsc")
    assert list(mapped["ModelID"]) == ["ACH-1", "ACH-3", "ACH-2"]
    assert list(mapped["map_method"]) == ["sanger_model_id", "cosmic_id", "stripped_name"]

    # Prefer ACH-2 during patient dedup if it was chosen in preprocess_summary
    cohorts = classify_external_cohorts(mapped["ModelID"].tolist(), model_df, cfg, preferred_ids={"ACH-2"})
    assert "ACH-2" in cohorts["pan_sarcoma"]
    assert "ACH-1" not in cohorts["pan_sarcoma"]
    assert "ACH-3" in cohorts["ewing_excluded"]


def test_evaluate_external_dataset_strict_non_prism_split() -> None:
    cfg = load_config("config.yaml")
    s_ov = ["S1", "S2", "S3"]
    s_indep = ["S4", "S5", "S6", "S7"]
    ctrl = [f"C{i}" for i in range(15)]
    all_ids = s_ov + s_indep + ctrl

    auc_vals = [0.25, 0.30, 0.28, 0.32, 0.35, 0.29, 0.31] + [0.80] * 15
    auc_mat = pd.DataFrame({"RSL3": auc_vals}, index=all_ids)
    ic50_mat = pd.DataFrame({"RSL3": [0.1] * 7 + [5.0] * 15}, index=all_ids)
    cohorts = {
        "pan_sarcoma": s_ov + s_indep,
        "ewing_excluded": s_indep,
        "control": ctrl,
    }
    res_df, ov_df = evaluate_external_dataset(
        "CTRPv2",
        auc_mat,
        ic50_mat,
        {"RSL3": "1S,3R-RSL-3"},
        cohorts,
        ["RSL3", "FIN56"],
        {"RSL3": "gpx4_ferroptosis", "FIN56": "gpx4_ferroptosis"},
        ("pan_sarcoma", "ewing_excluded", "pan_sarcoma_non_prism_independent"),
        pd.DataFrame(),
        cfg,
        prism_any_ids=set(s_ov),
        prism_per_drug={"RSL3": {"S1", "S2"}},
        include_subtype_means=True,
    )
    ov_r = ov_df[(ov_df["cohort"] == "pan_sarcoma") & (ov_df["drug_name"] == "RSL3")].iloc[0]
    assert int(ov_r["n_external_sarcoma"]) == 7
    assert int(ov_r["n_prism_overlap_any"]) == 3
    assert int(ov_r["n_prism_overlap_same_drug"]) == 2
    assert int(ov_r["n_independent_non_prism_any"]) == 4

    indep_r = res_df[(res_df["cohort"] == "pan_sarcoma_non_prism_independent") & (res_df["drug_name"] == "RSL3")].iloc[0]
    assert indep_r["status"] == "evaluated"
    assert int(indep_r["n_sarcoma"]) == 4
    assert float(indep_r["mean_diff_auc"]) < -0.4
    assert float(indep_r["ci95_low"]) <= float(indep_r["mean_diff_auc"]) <= float(indep_r["ci95_high"])
    assert "targeted_panel_BH_FDR" in str(indep_r["fdr_scope"])

    fin_r = res_df[(res_df["cohort"] == "pan_sarcoma") & (res_df["drug_name"] == "FIN56")].iloc[0]
    assert fin_r["status"] == "not_in_dataset"


def test_run_analyze_external_validation_missing_files_safe(tmp_path) -> None:
    cfg = load_config("config.yaml")
    cfg.data.files.ctrp_v2.filename = None
    cfg.data.files.gdsc2.filename = None
    cfg.data.files.gdsc1.filename = None
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "preprocess_summary.json").write_text(
        json.dumps({"cohorts": {"crispr": {"control_ids": [], "subtypes": {}}, "prism": {"control_ids": [], "subtypes": {}}}}),
        encoding="utf-8",
    )

    audit = run_analyze_external_validation(cfg, tmp_path)
    assert audit["enabled"] is True
    assert audit["n_ctrp_rows"] == 0
    assert audit["n_gdsc_rows"] == 0
    for fname in audit["output_files"].values():
        p = tmp_path / "results" / fname
        assert p.exists() and p.stat().st_size > 0
