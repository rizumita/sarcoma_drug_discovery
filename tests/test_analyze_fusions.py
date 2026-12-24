"""Unit tests for Step 4g: Sarcoma fusion gene catalog & FP-RMS vs FN-RMS stratification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarcoma_drug_discovery.analyze_fusions import (
    build_fusion_catalog,
    match_canonical_fusion,
    parse_fusion_partners,
    run_analyze_fusions,
)
from sarcoma_drug_discovery.config import PipelineConfig


def test_parse_fusion_partners_and_canonical_matching() -> None:
    assert parse_fusion_partners("PAX3--FOXO1") == ("PAX3", "FOXO1")
    assert parse_fusion_partners("EWSR1::FLI1") == ("EWSR1", "FLI1")
    assert parse_fusion_partners("", "SS18 (ENSG00000141380.1)", "SSX1 (ENSG00000126752.1)") == ("SS18", "SSX1")

    m_canon = match_canonical_fusion("PAX3", "FOXO1")
    assert m_canon == ("PAX3::FOXO1", "PAX3::FOXO1", False)

    m_rec = match_canonical_fusion("FLI1", "EWSR1")
    assert m_rec == ("EWSR1::FLI1 (reciprocal)", "EWSR1/FUS::ETS", True)

    assert match_canonical_fusion("XRCC4", "SUGCT") is None


def test_build_fusion_catalog_protects_rnaseq_unmeasured_and_filters_ffpm() -> None:
    cfg = PipelineConfig()
    cfg.statistics.fusions.min_ffpm = 0.5

    model_df = pd.DataFrame(
        [
            {"ModelID": "M1", "CellLineName": "RH30", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Alveolar Rhabdomyosarcoma"},
            {"ModelID": "M2", "CellLineName": "RD", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Embryonal Rhabdomyosarcoma"},
            {"ModelID": "M3", "CellLineName": "UNM_RMS", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Alveolar Rhabdomyosarcoma"},
            {"ModelID": "M4", "CellLineName": "LOW_FFPM", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Alveolar Rhabdomyosarcoma"},
            {"ModelID": "M5", "CellLineName": "EWS1", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Ewing Sarcoma", "OncotreeSubtype": "Ewing Sarcoma"},
        ]
    )
    fusion_df = pd.DataFrame(
        [
            {"ModelID": "M1", "FusionName": "PAX3--FOXO1", "LeftGene": "PAX3 (ENSG1)", "RightGene": "FOXO1 (ENSG2)", "FFPM": 2.4},
            {"ModelID": "M4", "FusionName": "PAX3--FOXO1", "LeftGene": "PAX3 (ENSG1)", "RightGene": "FOXO1 (ENSG2)", "FFPM": 0.1},  # below min_ffpm
            {"ModelID": "M5", "FusionName": "FLI1--EWSR1", "LeftGene": "FLI1 (ENSG3)", "RightGene": "EWSR1 (ENSG4)", "FFPM": 1.2},  # reciprocal
        ]
    )

    cat = build_fusion_catalog(
        model_df,
        fusion_df,
        cfg,
        rnaseq_model_ids={"M1", "M2", "M4", "M5"},  # M3 has NO RNA-seq
        crispr_all_ids={"M1", "M2", "M3", "M4", "M5"},
        prism_all_ids={"M1", "M2"},
        crispr_dedup_ids={"M1", "M2", "M3", "M4", "M5"},
        prism_dedup_ids={"M1", "M2"},
    ).set_index("ModelID")

    assert cat.loc["M1", "rms_fusion_group"] == "FP-RMS"
    assert cat.loc["M1", "concordance_flag"] == "Concordant (ARMS/FP-RMS)"
    assert cat.loc["M2", "rms_fusion_group"] == "FN-RMS"
    assert cat.loc["M2", "concordance_flag"] == "Concordant (ERMS/FN-RMS)"
    # CRITICAL: M3 lacks RNA-seq -> MUST NOT be classified as FN-RMS
    assert cat.loc["M3", "rms_fusion_group"] == "Unmeasured"
    assert cat.loc["M3", "primary_fusion_class"] == "RNA-seq Unmeasured"
    assert cat.loc["M3", "concordance_flag"] == "RNA-seq Unmeasured"
    # M4 had FFPM 0.1 < 0.5 -> filtered out
    assert cat.loc["M4", "rms_fusion_group"] == "FN-RMS"
    assert cat.loc["M4", "concordance_flag"] == "FN-ARMS (No PAX-FOXO1)"
    # M5 reciprocal EWSR1::FLI1 still validates Ewing
    assert cat.loc["M5", "primary_fusion_class"] == "EWSR1/FUS::ETS"
    assert cat.loc["M5", "concordance_flag"] == "Concordant"
    assert "reciprocal" in cat.loc["M5", "detected_canonical_fusions"]


def test_run_analyze_fusions_rms_comparison_ce_spotlight_and_stale_cleanup(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    cfg = PipelineConfig()
    cfg.data.files.omics_fusion.filename = "OmicsFusionFiltered.csv"
    cfg.statistics.fusions.min_samples_fusion_group = 3
    cfg.statistics.fusions.min_samples_control = 20

    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    res_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    res_dir.mkdir(parents=True)

    fp_ids = [f"FP{i}" for i in range(4)]
    fn_ids = [f"FN{i}" for i in range(4)]
    unm_ids = ["UNM1"]
    ctrl_ids = [f"C{i}" for i in range(25)]
    all_ids = fp_ids + fn_ids + unm_ids + ctrl_ids

    model_rows = []
    for mid in fp_ids:
        model_rows.append({"ModelID": mid, "CellLineName": mid, "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Alveolar Rhabdomyosarcoma"})
    for mid in fn_ids:
        model_rows.append({"ModelID": mid, "CellLineName": mid, "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Embryonal Rhabdomyosarcoma"})
    model_rows.append({"ModelID": "UNM1", "CellLineName": "UNM1", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Rhabdomyosarcoma", "OncotreeSubtype": "Rhabdomyosarcoma"})
    for mid in ctrl_ids:
        model_rows.append({"ModelID": mid, "CellLineName": mid, "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "NSCLC", "OncotreeSubtype": "LUAD"})
    pd.DataFrame(model_rows).to_csv(raw_dir / "Model.csv", index=False)

    fus_rows = [
        {"ModelID": mid, "FusionName": "PAX3--FOXO1", "LeftGene": "PAX3 (ENSG1)", "RightGene": "FOXO1 (ENSG2)", "FFPM": 1.8}
        for mid in fp_ids
    ] + [
        {"ModelID": mid, "FusionName": "CTRL--GENE", "LeftGene": "CTRL (ENSG9)", "RightGene": "GENE (ENSG10)", "FFPM": 0.5}
        for mid in fn_ids
    ]
    pd.DataFrame(fus_rows).to_csv(raw_dir / "OmicsFusionFiltered.csv", index=False)

    # CRISPR matrix: PAX3/FOXO1 selective in FP-RMS, GPX4 is CE spotlight
    crispr = pd.DataFrame(
        {
            "PAX3 (5077)": rng.normal(-0.05, 0.1, size=len(all_ids)),
            "FOXO1 (2308)": rng.normal(-0.05, 0.1, size=len(all_ids)),
            "MYOD1 (4654)": rng.normal(-0.05, 0.1, size=len(all_ids)),
            "GPX4 (2879)": rng.normal(-0.7, 0.1, size=len(all_ids)),
            "OTHER (999)": rng.normal(0.0, 0.1, size=len(all_ids)),
        },
        index=all_ids,
    )
    crispr.loc[fp_ids, "PAX3 (5077)"] = [-1.4, -1.3, -1.2, -1.5]
    crispr.loc[fp_ids, "FOXO1 (2308)"] = [-1.1, -1.2, -1.0, -1.3]
    crispr.loc[fp_ids + fn_ids, "MYOD1 (4654)"] = [-1.0, -0.9, -1.1, -1.0, -0.8, -0.9, -1.0, -0.85]
    crispr.loc[fp_ids, "GPX4 (2879)"] = [-1.5, -1.4, -1.6, -1.45]
    crispr.to_csv(proc_dir / "crispr_matrix.csv")

    prism = pd.DataFrame(
        {
            "CK_A": rng.normal(0.0, 0.15, size=len(all_ids)),
            "CK_B": rng.normal(0.0, 0.15, size=len(all_ids)),
        },
        index=all_ids,
    )
    prism.loc[fp_ids, "CK_A"] = [-2.0, -1.8, -2.1, -1.9]
    prism.to_csv(proc_dir / "prism_matrix.csv")
    pd.DataFrame(
        [
            {"compound_key": "CK_A", "drug_name": "drugA", "moa": "IGF1R inhibitor", "target": "IGF1R", "clinical_phase_raw": "Launched"},
            {"compound_key": "CK_B", "drug_name": "drugB", "moa": "Other", "target": "", "clinical_phase_raw": "Phase 1"},
        ]
    ).to_csv(proc_dir / "prism_meta.csv", index=False)

    summary = {
        "common_essentials": ["GPX4"],
        "cohorts": {
            "crispr": {
                "control_ids": ctrl_ids,
                "subtypes": {
                    "pan_sarcoma": {"label": "Pan-Sarcoma", "model_ids": fp_ids + fn_ids + unm_ids, "n_sarcoma": 9},
                    "rhabdomyosarcoma": {"label": "RMS", "model_ids": fp_ids + fn_ids + unm_ids, "n_sarcoma": 9},
                },
            },
            "prism": {
                "control_ids": ctrl_ids,
                "subtypes": {
                    "pan_sarcoma": {"label": "Pan-Sarcoma", "model_ids": fp_ids + fn_ids + unm_ids, "n_sarcoma": 9},
                    "rhabdomyosarcoma": {"label": "RMS", "model_ids": fp_ids + fn_ids + unm_ids, "n_sarcoma": 9},
                },
            },
        },
    }
    (proc_dir / "preprocess_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    audit = run_analyze_fusions(cfg, tmp_path)
    assert audit["rms_groups"]["crispr"]["fp_n"] == 4
    assert audit["rms_groups"]["crispr"]["fn_n"] == 4
    assert audit["rms_groups"]["crispr"]["unmeasured_n"] == 1

    rc = pd.read_csv(res_dir / "fusion_rms_crispr_comparison.csv").set_index("gene_symbol")
    assert rc.loc["PAX3", "selective_group"] == "FP-RMS selective"
    assert rc.loc["MYOD1", "selective_group"] == "Shared RMS dependency"
    # GPX4 spotlight CE recovered without polluting non-CE FDR
    assert bool(rc.loc["GPX4", "is_common_essential"]) is True
    assert bool(rc.loc["GPX4", "is_spotlight"]) is True
    assert np.isnan(rc.loc["GPX4", "fp_vs_fn_fdr"])
    assert rc.loc["GPX4", "fp_vs_fn_diff"] == pytest.approx(-0.7875, abs=0.25)

    rp = pd.read_csv(res_dir / "fusion_rms_prism_comparison.csv").set_index("compound_key")
    assert rp.loc["CK_A", "fp_vs_fn_diff"] < -1.0

    # Stale audit cleanup when disabled
    cfg.statistics.fusions.enabled = False
    assert run_analyze_fusions(cfg, tmp_path) == {}
    assert not (proc_dir / "fusion_audit.json").exists()


def test_ssx2b_paralog_and_lineage_mismatch_qc_alert() -> None:
    cfg = PipelineConfig()
    model_df = pd.DataFrame(
        [
            {"ModelID": "SS1", "CellLineName": "NCC-SS2-C1", "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Synovial Sarcoma", "OncotreeSubtype": "Synovial Sarcoma"},
            {"ModelID": "OS1", "CellLineName": "OSA1777", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
        ]
    )
    fusion_df = pd.DataFrame(
        [
            {"ModelID": "SS1", "FusionName": "SS18--SSX2B", "LeftGene": "SS18 (ENSG1)", "RightGene": "SSX2B (ENSG2)", "FFPM": 10.85},
            {"ModelID": "OS1", "FusionName": "SS18--SSX2", "LeftGene": "SS18 (ENSG1)", "RightGene": "SSX2 (ENSG3)", "FFPM": 8.74},
        ]
    )
    cat = build_fusion_catalog(
        model_df,
        fusion_df,
        cfg,
        rnaseq_model_ids={"SS1", "OS1"},
        crispr_all_ids={"OS1"},
        prism_all_ids=set(),
        crispr_dedup_ids={"OS1"},
        prism_dedup_ids=set(),
    ).set_index("ModelID")

    assert cat.loc["SS1", "primary_fusion_class"] == "SS18::SSX"
    assert cat.loc["SS1", "concordance_flag"] == "Concordant"
    assert cat.loc["OS1", "primary_fusion_class"] == "SS18::SSX"
    assert cat.loc["OS1", "concordance_flag"] == "Discordant (Lineage Mismatch: SS18::SSX in Osteosarcoma)"
