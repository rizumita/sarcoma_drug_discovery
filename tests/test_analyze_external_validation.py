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


def test_map_external_to_depmap_priority_and_dedup_missing_rate() -> None:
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

    # Matches preprocess.py dedup: ACH-2 has lower missing rate than ACH-1 so ACH-2 wins.
    auc_mat = pd.DataFrame(
        {
            "TALAZOPARIB": [0.3, 0.4, 0.7],
            "OLAPARIB": [np.nan, 0.6, 0.8],
        },
        index=["ACH-1", "ACH-2", "ACH-3"],
    )
    cohorts = classify_external_cohorts(auc_mat, model_df, cfg)
    assert "ACH-2" in cohorts["pan_sarcoma"]
    assert "ACH-1" not in cohorts["pan_sarcoma"]
    assert "ACH-3" in cohorts["ewing_excluded"]


def test_nan_lineage_excluded_from_control_cohort() -> None:
    cfg = load_config("config.yaml")
    model_df = pd.DataFrame(
        [
            {"ModelID": "S1", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma"},
            {"ModelID": "C_VALID", "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "Lung Adenocarcinoma"},
            {"ModelID": "C_NAN", "OncotreeLineage": np.nan, "OncotreePrimaryDisease": "Unknown"},
            {"ModelID": "C_EMPTY", "OncotreeLineage": "   ", "OncotreePrimaryDisease": "Unknown"},
        ]
    )
    auc_mat = pd.DataFrame({"RSL3": [0.3, 0.8, 0.75, 0.7]}, index=["S1", "C_VALID", "C_NAN", "C_EMPTY"])
    cohorts = classify_external_cohorts(auc_mat, model_df, cfg)
    assert cohorts["control"] == ["C_VALID"]
    assert "C_NAN" not in cohorts["control"]
    assert "C_EMPTY" not in cohorts["control"]


def test_subtype_means_strictly_scoped_and_overlap_evaluated() -> None:
    cfg = load_config("config.yaml")
    ew_ov = ["EW1", "EW2", "EW3"]
    os_ov = ["OS1", "OS2", "OS3"]
    os_indep = ["OS4", "OS5", "OS6"]
    ew_indep = ["EW4", "EW5", "EW6"]
    ctrl = [f"C{i}" for i in range(15)]
    all_ids = ew_ov + os_ov + os_indep + ew_indep + ctrl

    auc_vals = (
        [0.20, 0.22, 0.24]  # ew_ov mean = 0.22
        + [0.50, 0.52, 0.54]  # os_ov
        + [0.60, 0.62, 0.64]  # os_indep
        + [0.40, 0.42, 0.44]  # ew_indep mean = 0.42
        + [0.85] * 15
    )
    auc_mat = pd.DataFrame({"RSL3": auc_vals}, index=all_ids)
    ic50_mat = pd.DataFrame({"RSL3": [0.1] * 12 + [5.0] * 15}, index=all_ids)
    cohorts = {
        "pan_sarcoma": ew_ov + os_ov + os_indep + ew_indep,
        "ewing_excluded": os_ov + os_indep,
        "ewing_sarcoma": ew_ov + ew_indep,
        "osteosarcoma": os_ov + os_indep,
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
        ("pan_sarcoma", "ewing_excluded", "pan_sarcoma_prism_overlap", "pan_sarcoma_non_prism_independent"),
        pd.DataFrame(),
        cfg,
        prism_any_ids=set(ew_ov + os_ov),
        prism_per_drug={"RSL3": set(ew_ov)},
        has_prism_reference=True,
        include_subtype_means=True,
    )
    ov_r = ov_df[(ov_df["cohort"] == "pan_sarcoma") & (ov_df["drug_name"] == "RSL3")].iloc[0]
    assert int(ov_r["n_external_sarcoma"]) == 12
    assert int(ov_r["n_prism_overlap_any"]) == 6
    assert int(ov_r["n_prism_overlap_same_drug"]) == 3
    assert int(ov_r["n_independent_non_prism_any"]) == 6

    # Disjoint overlap + independent cohorts sum cleanly to pan_sarcoma
    r_pan = res_df[(res_df["cohort"] == "pan_sarcoma") & (res_df["drug_name"] == "RSL3")].iloc[0]
    r_excl = res_df[(res_df["cohort"] == "ewing_excluded") & (res_df["drug_name"] == "RSL3")].iloc[0]
    r_ov = res_df[(res_df["cohort"] == "pan_sarcoma_prism_overlap") & (res_df["drug_name"] == "RSL3")].iloc[0]
    r_indep = res_df[(res_df["cohort"] == "pan_sarcoma_non_prism_independent") & (res_df["drug_name"] == "RSL3")].iloc[0]
    assert int(r_ov["n_sarcoma"]) + int(r_indep["n_sarcoma"]) == int(r_pan["n_sarcoma"])

    # P1 #2 verification: subtype means are strictly scoped to each cohort's s_ids
    assert np.isclose(float(r_pan["mean_ewing"]), 0.32)
    assert pd.isna(r_excl["mean_ewing"])
    assert np.isclose(float(r_ov["mean_ewing"]), 0.22)
    assert np.isclose(float(r_indep["mean_ewing"]), 0.42)

    fin_r = res_df[(res_df["cohort"] == "pan_sarcoma") & (res_df["drug_name"] == "FIN56")].iloc[0]
    assert fin_r["status"] == "not_in_dataset"


def test_missing_prism_reference_marks_independence_unknown(tmp_path) -> None:
    cfg = load_config("config.yaml")
    raw = tmp_path / "data" / "raw"
    proc = tmp_path / "data" / "processed"
    raw.mkdir(parents=True)
    proc.mkdir(parents=True)

    ctrl_ids = [f"C{i}" for i in range(12)]
    s_ids = ["S1", "S2", "S3", "S4"]
    model_rows = [
        {"ModelID": m, "StrippedCellLineName": m, "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"}
        for m in s_ids
    ] + [
        {"ModelID": m, "StrippedCellLineName": m, "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "Lung Adenocarcinoma", "OncotreeSubtype": "Lung Adenocarcinoma"}
        for m in ctrl_ids
    ]
    pd.DataFrame(model_rows).to_csv(raw / "Model.csv", index=False)
    ctrp_rows = [{"cell_line": m, "drug_name": "1S,3R-RSL-3", "aac": 0.7 if m in s_ids else 0.2} for m in s_ids + ctrl_ids]
    pd.DataFrame(ctrp_rows).to_csv(raw / "mock_ctrp.csv", index=False)

    cfg.data.files.model.filename = "Model.csv"
    cfg.data.files.ctrp_v2.filename = "mock_ctrp.csv"
    cfg.data.files.gdsc2.filename = None
    cfg.data.files.gdsc1.filename = None
    cfg.data.files.omics_expression.filename = None

    # Intentionally omit prism_matrix.csv / prism_meta.csv even if preprocess_summary.json exists.
    (proc / "preprocess_summary.json").write_text(
        json.dumps({"cohorts": {"prism": {"subtypes": {"pan_sarcoma": {"model_ids": ["S1"]}}}}}),
        encoding="utf-8",
    )
    audit = run_analyze_external_validation(cfg, tmp_path)
    assert audit["has_prism_reference"] is False
    assert audit["has_prism_line_reference"] is False
    assert audit["has_prism_drug_reference"] is False
    assert audit["sources"]["ctrp_v2"]["n_sarcoma_non_prism"] is None

    ctrp_df = pd.read_csv(tmp_path / "results" / "external_ctrp_gpx4_validation.csv")
    indep = ctrp_df[(ctrp_df["cohort"] == "pan_sarcoma_non_prism_independent") & (ctrp_df["drug_name"] == "RSL3")].iloc[0]
    ov = ctrp_df[(ctrp_df["cohort"] == "pan_sarcoma_prism_overlap") & (ctrp_df["drug_name"] == "RSL3")].iloc[0]
    assert indep["status"] == "prism_reference_missing"
    assert ov["status"] == "prism_reference_missing"
    assert int(indep["n_sarcoma"]) == 0

    ov_df = pd.read_csv(tmp_path / "results" / "external_cell_line_overlap.csv")
    ov_row = ov_df[(ov_df["cohort"] == "pan_sarcoma") & (ov_df["drug_name"] == "RSL3")].iloc[0]
    assert ov_row["status"] == "prism_reference_missing"
    assert pd.isna(ov_row["n_prism_overlap_any"])
    assert pd.isna(ov_row["n_independent_non_prism_any"])
    assert pd.isna(ov_row["n_prism_overlap_same_drug"])
    assert pd.isna(ov_row["n_independent_non_prism_same_drug"])


def test_pre_dedup_prism_measured_and_same_patient_lines_not_independent(tmp_path) -> None:
    cfg = load_config("config.yaml")
    raw = tmp_path / "data" / "raw"
    proc = tmp_path / "data" / "processed"
    raw.mkdir(parents=True)
    proc.mkdir(parents=True)

    # PT_DEDUP: S_REP kept in dedup summary, S_DROPPED still measured in prism_matrix.csv
    # PT_SIB: S_PRISM_ONLY measured in prism_matrix.csv, S_EXT_SIB only in external screen
    # S_INDEP1..S_INDEP3: genuinely non-PRISM independent patients
    sarc_rows = [
        {"ModelID": "S_REP", "PatientID": "PT_DEDUP", "StrippedCellLineName": "S_REP", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Ewing Sarcoma", "OncotreeSubtype": "Ewing Sarcoma"},
        {"ModelID": "S_DROPPED", "PatientID": "PT_DEDUP", "StrippedCellLineName": "S_DROPPED", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Ewing Sarcoma", "OncotreeSubtype": "Ewing Sarcoma"},
        {"ModelID": "S_PRISM_ONLY", "PatientID": "PT_SIB", "StrippedCellLineName": "S_PRISM_ONLY", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Alveolar Rhabdomyosarcoma"},
        {"ModelID": "S_EXT_SIB", "PatientID": "PT_SIB", "StrippedCellLineName": "S_EXT_SIB", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Alveolar Rhabdomyosarcoma"},
        {"ModelID": "S_INDEP1", "PatientID": "PT_I1", "StrippedCellLineName": "S_INDEP1", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
        {"ModelID": "S_INDEP2", "PatientID": "PT_I2", "StrippedCellLineName": "S_INDEP2", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
        {"ModelID": "S_INDEP3", "PatientID": "PT_I3", "StrippedCellLineName": "S_INDEP3", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
    ]
    ctrl_ids = [f"C{i}" for i in range(12)]
    ctrl_rows = [
        {"ModelID": m, "PatientID": f"PT_{m}", "StrippedCellLineName": m, "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "Lung Adenocarcinoma", "OncotreeSubtype": "Lung Adenocarcinoma"}
        for m in ctrl_ids
    ]
    pd.DataFrame(sarc_rows + ctrl_rows).to_csv(raw / "Model.csv", index=False)

    # Pre-dedup PRISM matrix includes S_DROPPED & S_PRISM_ONLY (not S_EXT_SIB or S_INDEP*)
    prism_mat = pd.DataFrame(
        {"CK_ERASTIN": [0.4, 0.45, 0.5, 0.8]},
        index=["S_REP", "S_DROPPED", "S_PRISM_ONLY", "C0"],
    )
    prism_mat.index.name = "ModelID"
    prism_mat.to_csv(proc / "prism_matrix.csv")
    pd.DataFrame([{"compound_key": "CK_ERASTIN", "drug_name": "ERASTIN"}]).to_csv(proc / "prism_meta.csv", index=False)

    # Post-dedup summary intentionally contains only S_REP to simulate the bug
    (proc / "preprocess_summary.json").write_text(
        json.dumps({"cohorts": {"prism": {"subtypes": {"pan_sarcoma": {"model_ids": ["S_REP"]}}}}}),
        encoding="utf-8",
    )

    ext_sarc = ["S_DROPPED", "S_EXT_SIB", "S_INDEP1", "S_INDEP2", "S_INDEP3"]
    ctrp_rows = [
        {"cell_line": m, "drug_name": "Erastin", "aac": 0.7 if m in ext_sarc else 0.2}
        for m in ext_sarc + ctrl_ids
    ]
    pd.DataFrame(ctrp_rows).to_csv(raw / "mock_ctrp.csv", index=False)

    cfg.data.files.model.filename = "Model.csv"
    cfg.data.files.ctrp_v2.filename = "mock_ctrp.csv"
    cfg.data.files.gdsc2.filename = None
    cfg.data.files.gdsc1.filename = None
    cfg.data.files.omics_expression.filename = None

    audit = run_analyze_external_validation(cfg, tmp_path)
    assert audit["has_prism_line_reference"] is True
    assert audit["has_prism_drug_reference"] is True
    assert audit["prism_reference_scope"] == "pre_dedup_measured_model_and_patient_ids"
    assert audit["n_prism_measured_models"] == 4
    assert audit["sources"]["ctrp_v2"]["n_sarcoma_non_prism"] == 3

    ov_df = pd.read_csv(tmp_path / "results" / "external_cell_line_overlap.csv")
    ov_r = ov_df[(ov_df["cohort"] == "pan_sarcoma") & (ov_df["drug_name"] == "ERASTIN")].iloc[0]
    assert ov_r["status"] == "evaluated"
    assert int(ov_r["n_external_sarcoma"]) == 5
    assert int(ov_r["n_prism_overlap_any"]) == 2
    assert int(ov_r["n_prism_overlap_same_drug"]) == 2
    assert int(ov_r["n_independent_non_prism_any"]) == 3
    assert int(ov_r["n_independent_non_prism_same_drug"]) == 3

    ctrp_df = pd.read_csv(tmp_path / "results" / "external_ctrp_gpx4_validation.csv")
    indep = ctrp_df[(ctrp_df["cohort"] == "pan_sarcoma_non_prism_independent") & (ctrp_df["drug_name"] == "ERASTIN")].iloc[0]
    ov = ctrp_df[(ctrp_df["cohort"] == "pan_sarcoma_prism_overlap") & (ctrp_df["drug_name"] == "ERASTIN")].iloc[0]
    assert int(indep["n_sarcoma"]) == 3
    assert int(ov["n_sarcoma"]) == 2


def test_missing_prism_meta_separates_line_and_drug_overlap_reference(tmp_path) -> None:
    cfg = load_config("config.yaml")
    raw = tmp_path / "data" / "raw"
    proc = tmp_path / "data" / "processed"
    raw.mkdir(parents=True)
    proc.mkdir(parents=True)

    s_ids = ["S1", "S2", "S3", "S4"]
    ctrl_ids = [f"C{i}" for i in range(12)]
    model_rows = [
        {"ModelID": m, "StrippedCellLineName": m, "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"}
        for m in s_ids
    ] + [
        {"ModelID": m, "StrippedCellLineName": m, "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "Lung Adenocarcinoma", "OncotreeSubtype": "Lung Adenocarcinoma"}
        for m in ctrl_ids
    ]
    pd.DataFrame(model_rows).to_csv(raw / "Model.csv", index=False)

    # Provide prism_matrix.csv (S1 measured) but intentionally omit prism_meta.csv.
    prism_mat = pd.DataFrame({"CK1": [0.4, 0.9]}, index=["S1", "C0"])
    prism_mat.index.name = "ModelID"
    prism_mat.to_csv(proc / "prism_matrix.csv")

    ctrp_rows = [
        {"cell_line": m, "drug_name": "1S,3R-RSL-3", "aac": 0.7 if m in s_ids else 0.2}
        for m in s_ids + ctrl_ids
    ]
    pd.DataFrame(ctrp_rows).to_csv(raw / "mock_ctrp.csv", index=False)

    cfg.data.files.model.filename = "Model.csv"
    cfg.data.files.ctrp_v2.filename = "mock_ctrp.csv"
    cfg.data.files.gdsc2.filename = None
    cfg.data.files.gdsc1.filename = None
    cfg.data.files.omics_expression.filename = None

    audit = run_analyze_external_validation(cfg, tmp_path)
    assert audit["has_prism_reference"] is True
    assert audit["has_prism_line_reference"] is True
    assert audit["has_prism_drug_reference"] is False
    assert audit["sources"]["ctrp_v2"]["n_sarcoma_non_prism"] == 3

    ov_df = pd.read_csv(tmp_path / "results" / "external_cell_line_overlap.csv")
    ov_r = ov_df[(ov_df["cohort"] == "pan_sarcoma") & (ov_df["drug_name"] == "RSL3")].iloc[0]
    assert ov_r["status"] == "evaluated_prism_meta_missing"
    assert int(ov_r["n_external_sarcoma"]) == 4
    assert int(ov_r["n_prism_overlap_any"]) == 1
    assert int(ov_r["n_independent_non_prism_any"]) == 3
    assert pd.isna(ov_r["n_prism_overlap_same_drug"])
    assert pd.isna(ov_r["n_independent_non_prism_same_drug"])

    ov_miss = ov_df[(ov_df["cohort"] == "pan_sarcoma") & (ov_df["drug_name"] == "FIN56")].iloc[0]
    assert ov_miss["status"] == "not_in_dataset"
    assert int(ov_miss["n_prism_overlap_any"]) == 0
    assert int(ov_miss["n_independent_non_prism_any"]) == 0
    assert pd.isna(ov_miss["n_prism_overlap_same_drug"])
    assert pd.isna(ov_miss["n_independent_non_prism_same_drug"])

    ctrp_df = pd.read_csv(tmp_path / "results" / "external_ctrp_gpx4_validation.csv")
    indep = ctrp_df[(ctrp_df["cohort"] == "pan_sarcoma_non_prism_independent") & (ctrp_df["drug_name"] == "RSL3")].iloc[0]
    assert indep["status"] == "evaluated"
    assert int(indep["n_sarcoma"]) == 3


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
