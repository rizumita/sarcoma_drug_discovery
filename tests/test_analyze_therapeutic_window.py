"""Unit tests for Pillar 1 GTEx v10 + HPA therapeutic window & ADC/CAR-T surfaceome analysis."""

from __future__ import annotations

import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarcoma_drug_discovery.analyze_therapeutic_window import (
    SPECIAL_LITERATURE_EPITOPE_NOTES,
    _sanitize_finite_df,
    _write_strict_json,
    build_part_b_surfaceome_table,
    classify_compartment,
    classify_therapeutic_window_tier,
    evaluate_adc_cart_eligibility,
    load_depmap_sarcoma_expression,
    load_hpa_surfaceome_annotations,
    missing_ihc_defaults,
    parse_gtex_gct,
    summarize_gtex_tissues,
    summarize_hpa_normal_ihc,
)


def _write_gct_gz(path: Path, header: list[str], rows: list[list[object]]) -> None:
    lines = ["#1.2", f"{len(rows)}\t{len(header) - 2}", "\t".join(header)]
    for r in rows:
        lines.append("\t".join(str(x) for x in r))
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_tsv_zip(path: Path, member: str, df: pd.DataFrame) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member, df.to_csv(sep="\t", index=False))


def test_parse_gtex_gct_and_conservative_max(tmp_path: Path) -> None:
    gct = tmp_path / "mini.gct.gz"
    header = [
        "Name",
        "Description",
        "Heart_Left_Ventricle",
        "Heart_Atrial_Appendage",
        "Brain_Cortex",
        "Brain_Cerebellum",
        "Kidney_Cortex",
        "Kidney_Medulla",
        "Liver",
        "Liver_Hepatocyte",
        "Lung",
        "Whole_Blood",
        "Spleen",
        "Nerve_Tibial",
        "Pancreas",
        "Pancreas_Islets",
        "Colon_Sigmoid",
        "Cells_Cultured_fibroblasts",
    ]
    rows = [
        ["ENSG1.1", "GPX4", 100, 120, 80, 90, 70, 60, 110, 140, 85, 50, 95, 250, 130, 150, 40, 999],
        # Duplicate symbol: conservative max should pick 300 in Nerve_Tibial.
        ["ENSG1.2", "gpx4", 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 300, 10, 10, 10, 10],
        ["ENSG2.1", "SAFE1", 0.5, 0.2, 0.1, 0.3, 0.0, 0.1, 0.2, 0.2, 0.4, 0.1, 0.3, 0.8, 0.2, 0.1, 1.5, 500],
    ]
    _write_gct_gz(gct, header, rows)

    df = parse_gtex_gct(gct)
    assert set(df.index) == {"GPX4", "SAFE1"}
    assert df.loc["GPX4", "Nerve_Tibial"] == pytest.approx(300.0)
    assert df.loc["GPX4", "Heart_Atrial_Appendage"] == pytest.approx(120.0)

    summary = summarize_gtex_tissues(df)
    assert summary.loc["GPX4", "vital_max_tpm"] == pytest.approx(300.0)
    assert summary.loc["GPX4", "vital_max_organ"] == "Nerve_Tibial"
    assert summary.loc["GPX4", "gtex_liver_hepatocyte_tpm"] == pytest.approx(140.0)
    # Cultured fibroblasts (999 / 500) must be excluded from nonvital_max_tpm.
    assert summary.loc["GPX4", "nonvital_max_tpm"] == pytest.approx(40.0)
    assert summary.loc["SAFE1", "nonvital_max_tpm"] == pytest.approx(1.5)
    assert summary.loc["SAFE1", "gi_skin_max_tpm"] == pytest.approx(1.5)


def test_therapeutic_window_tier_rules_partial_ihc_and_strict_tier() -> None:
    # 1. Low RNA + measured Low/Not detected reliable IHC with FULL coverage -> Favorable (strict too when Enhanced/Supported full)
    res_fav = classify_therapeutic_window_tier(
        vital_max_tpm=1.2,
        vital_median_tpm=0.1,
        hpa_vital_ihc_status="measured",
        hpa_vital_max_level="Not detected",
        hpa_vital_reliable_max_level="Not detected",
        hpa_vital_n_organs_high=0,
        hpa_vital_n_organs_measured=7,
        hpa_vital_all_core_organs_measured=True,
        hpa_vital_strict_max_level="Not detected",
        hpa_vital_n_organs_strict_measured=6,
        hpa_vital_strict_all_core_organs_measured=True,
        hpa_vital_n_organs_strict_high=0,
    )
    assert res_fav["therapeutic_window_tier"] == "Favorable"
    assert res_fav["therapeutic_window_tier_strict_ihc"] == "Favorable"
    assert res_fav["partial_ihc_coverage"] is False

    # 2. Low RNA + Approved-only full coverage (strict Enhanced/Supported missing) -> Favorable standard, Moderate_Caution strict!
    res_appr = classify_therapeutic_window_tier(
        vital_max_tpm=1.2,
        vital_median_tpm=0.1,
        hpa_vital_ihc_status="measured",
        hpa_vital_max_level="Not detected",
        hpa_vital_reliable_max_level="Not detected",
        hpa_vital_n_organs_high=0,
        hpa_vital_n_organs_measured=7,
        hpa_vital_all_core_organs_measured=True,
        hpa_vital_strict_max_level="missing",
        hpa_vital_n_organs_strict_measured=0,
        hpa_vital_strict_all_core_organs_measured=False,
    )
    assert res_appr["therapeutic_window_tier"] == "Favorable"
    assert res_appr["therapeutic_window_tier_strict_ihc"] == "Moderate_Caution"

    # 3. Low RNA + PARTIAL IHC coverage (<6 organs or missing core organ) -> capped at Moderate_Caution!
    res_partial = classify_therapeutic_window_tier(
        vital_max_tpm=1.0,
        vital_median_tpm=0.1,
        hpa_vital_ihc_status="measured",
        hpa_vital_max_level="Not detected",
        hpa_vital_reliable_max_level="Not detected",
        hpa_vital_n_organs_high=0,
        hpa_vital_n_organs_measured=5,
        hpa_vital_all_core_organs_measured=True,
    )
    assert res_partial["partial_ihc_coverage"] is True
    assert res_partial["therapeutic_window_tier"] == "Moderate_Caution"
    assert "partial_coverage" in res_partial["window_tier_reason"]

    res_missing_core = classify_therapeutic_window_tier(
        vital_max_tpm=1.0,
        vital_median_tpm=0.1,
        hpa_vital_ihc_status="measured",
        hpa_vital_max_level="Not detected",
        hpa_vital_reliable_max_level="Not detected",
        hpa_vital_n_organs_high=0,
        hpa_vital_n_organs_measured=7,
        hpa_vital_all_core_organs_measured=False,
    )
    assert res_missing_core["partial_ihc_coverage"] is True
    assert res_missing_core["therapeutic_window_tier"] == "Moderate_Caution"

    # 4. Low RNA + MISSING IHC -> MUST be Moderate_Caution (NEVER Favorable!)
    res_miss = classify_therapeutic_window_tier(
        vital_max_tpm=0.2,
        vital_median_tpm=0.0,
        hpa_vital_ihc_status="missing",
        hpa_vital_max_level="missing",
        hpa_vital_reliable_max_level="missing",
        hpa_vital_n_organs_high=0,
    )
    assert res_miss["therapeutic_window_tier"] == "Moderate_Caution"
    assert res_miss["ihc_risk_flag"] == "unmeasured"

    # 5. High RNA (>=20 TPM) -> High_Vital_Organ_Risk even if IHC missing
    res_high_rna = classify_therapeutic_window_tier(
        vital_max_tpm=317.3,
        vital_median_tpm=229.1,
        hpa_vital_ihc_status="missing",
        hpa_vital_max_level="missing",
        hpa_vital_reliable_max_level="missing",
        hpa_vital_n_organs_high=0,
    )
    assert res_high_rna["therapeutic_window_tier"] == "High_Vital_Organ_Risk"
    assert res_high_rna["rna_risk_flag"] == "High"


def test_hpa_normal_ihc_reliability_and_partial_coverage(tmp_path: Path) -> None:
    ihc_zip = tmp_path / "normal_ihc.tsv.zip"
    df_ihc = pd.DataFrame(
        [
            # GENE1: High only in Uncertain, Low in Supported (only 2 organs -> partial)
            {"Gene name": "GENE1", "Tissue": "Heart muscle", "Cell type": "myocytes", "Level": "High", "Reliability": "Uncertain"},
            {"Gene name": "GENE1", "Tissue": "Liver", "Cell type": "hepatocytes", "Level": "Low", "Reliability": "Supported"},
            # GENE2: Only Not representative -> must NOT appear as measured
            {"Gene name": "GENE2", "Tissue": "Liver", "Cell type": "hepatocytes", "Level": "Not representative", "Reliability": "Approved"},
            # GENE4: Full core + >=6 organs with Approved only (strict should be missing!)
            {"Gene name": "GENE4", "Tissue": "Heart muscle", "Cell type": "myocytes", "Level": "Not detected", "Reliability": "Approved"},
            {"Gene name": "GENE4", "Tissue": "Cerebral cortex", "Cell type": "neurons", "Level": "Not detected", "Reliability": "Approved"},
            {"Gene name": "GENE4", "Tissue": "Kidney", "Cell type": "tubules", "Level": "Not detected", "Reliability": "Approved"},
            {"Gene name": "GENE4", "Tissue": "Liver", "Cell type": "hepatocytes", "Level": "Not detected", "Reliability": "Approved"},
            {"Gene name": "GENE4", "Tissue": "Lung", "Cell type": "pneumocytes", "Level": "Not detected", "Reliability": "Approved"},
            {"Gene name": "GENE4", "Tissue": "Spleen", "Cell type": "lymphoid", "Level": "Not detected", "Reliability": "Approved"},
        ]
    )
    _write_tsv_zip(ihc_zip, "normal_ihc_data.tsv", df_ihc)

    out = summarize_hpa_normal_ihc(ihc_zip)
    assert out.loc["GENE1", "hpa_vital_max_level"] == "High"
    assert out.loc["GENE1", "hpa_vital_max_reliability"] == "Uncertain"
    assert out.loc["GENE1", "hpa_vital_reliable_max_level"] == "Low"
    assert bool(out.loc["GENE1", "partial_ihc_coverage"]) is True
    assert "GENE2" not in out.index

    assert bool(out.loc["GENE4", "partial_ihc_coverage"]) is False
    assert bool(out.loc["GENE4", "hpa_vital_all_core_organs_measured"]) is True
    assert out.loc["GENE4", "hpa_vital_reliable_max_level"] == "Not detected"
    assert out.loc["GENE4", "hpa_vital_strict_max_level"] == "missing"

    defaults = missing_ihc_defaults()
    assert defaults["hpa_vital_max_level"] == "missing"
    assert defaults["hpa_vital_max_reliability"] == "unmeasured"
    assert defaults["partial_ihc_coverage"] is True


def test_hpa_surfaceome_excludes_uncertain_pm_and_separates_modality(tmp_path: Path) -> None:
    pa_zip = tmp_path / "proteinatlas.tsv.zip"
    sub_zip = tmp_path / "subcellular.tsv.zip"

    pa_df = pd.DataFrame(
        [
            {"Gene": "LRRC15", "Ensembl": "ENSG1", "Protein class": "Predicted membrane proteins", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "LRRC15"},
            {"Gene": "CD276", "Ensembl": "ENSG2", "Protein class": "CD markers, Predicted membrane proteins", "Secretome location": "", "Reliability (IH)": "Supported", "Gene description": "B7-H3"},
            {"Gene": "CEP55", "Ensembl": "ENSG3", "Protein class": "Predicted intracellular proteins", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "CEP55"},
            {"Gene": "SOX11", "Ensembl": "ENSG4", "Protein class": "Predicted intracellular proteins, Transcription factors", "Secretome location": "", "Reliability (IH)": "Supported", "Gene description": "SOX11"},
            {"Gene": "RAPSN", "Ensembl": "ENSG5", "Protein class": "Predicted intracellular proteins", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "RAPSN"},
            {"Gene": "PRAME", "Ensembl": "ENSG6", "Protein class": "Plasma proteins, Predicted intracellular proteins", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "PRAME"},
            {"Gene": "PREDONLY", "Ensembl": "ENSG7", "Protein class": "Predicted membrane proteins", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "PREDONLY"},
        ]
    )
    sub_df = pd.DataFrame(
        [
            {"Gene name": "LRRC15", "Reliability": "Approved", "Main location": "Vesicles", "Additional location": "Plasma membrane", "Enhanced": "", "Supported": "", "Approved": "Plasma membrane;Vesicles", "Uncertain": ""},
            # Overall Uncertain + PM in Uncertain -> MUST NOT be validated_plasma_membrane
            {"Gene name": "CEP55", "Reliability": "Uncertain", "Main location": "Plasma membrane", "Additional location": "Cytosol", "Enhanced": "", "Supported": "Cytosol", "Approved": "", "Uncertain": "Plasma membrane"},
            # Overall Supported (Nucleoplasm), BUT PM specifically in Uncertain -> MUST NOT be validated_plasma_membrane!
            {"Gene name": "SOX11", "Reliability": "Supported", "Main location": "Nucleoplasm", "Additional location": "Plasma membrane", "Enhanced": "", "Supported": "Nucleoplasm", "Approved": "", "Uncertain": "Plasma membrane"},
            # PM Approved, BUT Predicted intracellular proteins -> noncanonical_or_intracellular!
            {"Gene name": "RAPSN", "Reliability": "Approved", "Main location": "Cytosol;Plasma membrane", "Additional location": "", "Enhanced": "", "Supported": "", "Approved": "Cytosol;Plasma membrane", "Uncertain": ""},
            {"Gene name": "PRAME", "Reliability": "Approved", "Main location": "Nucleoplasm", "Additional location": "Plasma membrane", "Enhanced": "", "Supported": "Plasma membrane", "Approved": "Nucleoplasm", "Uncertain": ""},
        ]
    )
    _write_tsv_zip(pa_zip, "proteinatlas.tsv", pa_df)
    _write_tsv_zip(sub_zip, "subcellular_location.tsv", sub_df)

    surf = load_hpa_surfaceome_annotations(pa_zip, sub_zip)

    # LRRC15: canonical_surface_antigen + validated additional PM
    assert surf.loc["LRRC15", "surface_evidence_tier"] == "validated_plasma_membrane"
    assert surf.loc["LRRC15", "hpa_pm_reliability"] == "Approved"
    assert bool(surf.loc["LRRC15", "is_main_plasma_membrane"]) is False
    assert bool(surf.loc["LRRC15", "is_additional_plasma_membrane"]) is True
    assert surf.loc["LRRC15", "antigen_modality_class"] == "canonical_surface_antigen"
    assert bool(surf.loc["LRRC15", "extracellular_access_verified"]) is False

    # CD276: predicted membrane + CD marker -> canonical_surface_antigen
    assert surf.loc["CD276", "surface_evidence_tier"] == "predicted_membrane_only"
    assert surf.loc["CD276", "antigen_modality_class"] == "canonical_surface_antigen"

    # PREDONLY: predicted membrane without high-conf PM or CD marker -> predicted_membrane_unconfirmed_loc
    assert surf.loc["PREDONLY", "antigen_modality_class"] == "predicted_membrane_unconfirmed_loc"

    # CEP55 & SOX11: Uncertain PM MUST NEVER be validated_plasma_membrane & MUST be noncanonical_or_intracellular
    for g in ("CEP55", "SOX11"):
        assert surf.loc[g, "surface_evidence_tier"] == "uncertain_pm_only"
        assert surf.loc[g, "hpa_pm_reliability"] == "Uncertain"
        assert bool(surf.loc[g, "is_validated_plasma_membrane"]) is False
        assert bool(surf.loc[g, "in_strict_hpa_surfaceome"]) is False
        assert surf.loc[g, "antigen_modality_class"] == "noncanonical_or_intracellular"

    # RAPSN & PRAME: intracellular protein class -> noncanonical_or_intracellular
    for g in ("RAPSN", "PRAME"):
        assert surf.loc[g, "antigen_modality_class"] == "noncanonical_or_intracellular"
        assert bool(surf.loc[g, "extracellular_access_verified"]) is False

    # PRAME retains explicit PubMed 29029482 literature epitope note.
    assert "29029482" in SPECIAL_LITERATURE_EPITOPE_NOTES["PRAME"]

    # ADC vs CAR-T computational primary screen-pass separation (incl. tumor-intrinsic CAR-T flag)
    assert evaluate_adc_cart_eligibility("canonical_surface_antigen", "Favorable", "putative_tumor_intrinsic") == {
        "adc_primary_screen_pass": True,
        "cart_primary_screen_pass": True,
        "cart_tumor_intrinsic_screen_pass": True,
    }
    # CAF/stroma-enriched (e.g. ADAM12): passes primary CAR-T screen, NOT tumor-intrinsic CAR-T screen!
    assert evaluate_adc_cart_eligibility("canonical_surface_antigen", "Favorable", "caf_stroma_enriched") == {
        "adc_primary_screen_pass": True,
        "cart_primary_screen_pass": True,
        "cart_tumor_intrinsic_screen_pass": False,
    }
    assert evaluate_adc_cart_eligibility("canonical_surface_antigen", "Moderate_Caution", "putative_tumor_intrinsic") == {
        "adc_primary_screen_pass": True,
        "cart_primary_screen_pass": False,
        "cart_tumor_intrinsic_screen_pass": False,
    }
    assert evaluate_adc_cart_eligibility("canonical_surface_antigen", "High_Vital_Organ_Risk", "putative_tumor_intrinsic") == {
        "adc_primary_screen_pass": False,
        "cart_primary_screen_pass": False,
        "cart_tumor_intrinsic_screen_pass": False,
    }
    assert evaluate_adc_cart_eligibility("noncanonical_or_intracellular", "Favorable", "putative_tumor_intrinsic") == {
        "adc_primary_screen_pass": False,
        "cart_primary_screen_pass": False,
        "cart_tumor_intrinsic_screen_pass": False,
    }


def test_depmap_loader_excludes_ach001275_and_deduplicates_patient(tmp_path: Path) -> None:
    model_csv = tmp_path / "Model.csv"
    expr_csv = tmp_path / "expr.csv"

    pd.DataFrame(
        [
            {"ModelID": "ACH-001275", "PatientID": "PT-BAD", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            {"ModelID": "ACH-OS1", "PatientID": "PT-OS1", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            {"ModelID": "ACH-OS2A", "PatientID": "PT-OS2", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            {"ModelID": "ACH-OS2B", "PatientID": "PT-OS2", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            {"ModelID": "ACH-MP1", "PatientID": "PT-MP1", "OncotreeLineage": "Peripheral Nervous System", "OncotreePrimaryDisease": "Nerve Sheath Tumor", "OncotreeSubtype": "Malignant Peripheral Nerve Sheath Tumor"},
        ]
    ).to_csv(model_csv, index=False)

    pd.DataFrame(
        [
            {"Unnamed: 0": "ACH-001275", "CD99 (4267)": 8.0, "FGFR4 (2264)": 7.0},
            {"Unnamed: 0": "ACH-OS1", "CD99 (4267)": 3.0, "FGFR4 (2264)": 1.0},
            {"Unnamed: 0": "ACH-OS2A", "CD99 (4267)": 2.0, "FGFR4 (2264)": np.nan},
            {"Unnamed: 0": "ACH-OS2B", "CD99 (4267)": 2.5, "FGFR4 (2264)": 1.2},
            {"Unnamed: 0": "ACH-MP1", "CD99 (4267)": 4.0, "FGFR4 (2264)": 0.5},
        ]
    ).to_csv(expr_csv, index=False)

    expr_df, subtype_models, qc = load_depmap_sarcoma_expression(model_csv, expr_csv)
    assert "ACH-001275" not in subtype_models["OS"]
    assert "ACH-001275" not in expr_df.index
    assert qc["ach_001275_excluded_from_os"] is True
    assert subtype_models["OS"] == ["ACH-OS1", "ACH-OS2B"]
    assert subtype_models["MPNST"] == ["ACH-MP1"]


def test_classify_compartment_indeterminate_on_missing_corr_no_sentinel_bias() -> None:
    assert classify_compartment(5.5, 0.10, 0.05) == "putative_tumor_intrinsic"
    assert classify_compartment(0.5, 0.72, 0.25) == "caf_stroma_enriched"
    assert classify_compartment(4.0, 0.61, 0.25) == "caf_stroma_enriched"
    assert classify_compartment(0.2, 0.20, 0.78) == "immune_microenv_enriched"
    assert classify_compartment(4.2, 0.47, 0.15) == "mixed"
    # Missing either correlation MUST return indeterminate (no -9.0 sentinel fill!)
    assert classify_compartment(5.5, np.nan, 0.10, patient_measured=True) == "indeterminate"
    assert classify_compartment(5.5, 0.70, np.nan, patient_measured=True) == "indeterminate"
    assert classify_compartment(5.5, np.nan, np.nan, patient_measured=True) == "indeterminate"
    assert classify_compartment(5.0, np.nan, np.nan, patient_measured=False) == "not_in_patient_panel"


def test_part_b_schema_matched_subtype_and_zero_raw_rsem_tpm_subtraction() -> None:
    screen_df = pd.DataFrame(
        {
            "is_clinical_positive_control": [True, False],
            "depmap_pan_sarcoma_median_log2tpm": [5.0, 5.0],
            "depmap_best_subtype": ["SS", "SS"],
            "depmap_best_subtype_median_log2tpm": [6.0, 7.0],
            "depmap_median_log2tpm_os": [0.5, 6.0],     # TESTSURF low in OS, CEP55 high in OS
            "depmap_median_log2tpm_lms": [5.5, 6.5],    # matched to TCGA LMS
            "depmap_median_log2tpm_ddlps": [4.0, 6.0],
            "depmap_best_subtype_frac_tpm_ge_10": [0.9, 0.9],
            "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max": [5.0, 6.0],
            "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_median": [5.8, 6.8],
            "vital_max_tpm": [1.0, 1.0],
            "vital_median_tpm": [0.1, 0.1],
            "vital_max_organ": ["Lung", "Lung"],
            "nonvital_max_tpm": [2.0, 2.0],
            "nonvital_max_organ": ["Testis", "Testis"],
            "gi_skin_max_tpm": [0.5, 0.5],
            "surface_evidence_tier": ["validated_plasma_membrane", "uncertain_pm_only"],
            "antigen_modality_class": ["canonical_surface_antigen", "noncanonical_or_intracellular"],
            "extracellular_access_verified": [False, False],
            "in_strict_hpa_surfaceome": [True, False],
            "is_validated_plasma_membrane": [True, False],
            "is_main_plasma_membrane": [True, True],
            "is_additional_plasma_membrane": [False, False],
            "is_plasma_membrane_any": [True, True],
            "hpa_pm_reliability": ["Supported", "Uncertain"],
            "subcellular_reliability": ["Supported", "Uncertain"],
            "is_predicted_membrane": [True, False],
            "is_cd_marker": [False, False],
            "secretome_location": ["", ""],
            "protein_class": ["Predicted membrane proteins", "Predicted intracellular proteins"],
            "depmap_surface_screen_score": [9.5, 8.0],
        },
        index=pd.Index(["TESTSURF", "CEP55"], name="gene_symbol"),
    )
    ihc_df = pd.DataFrame(columns=list(missing_ihc_defaults().keys())).rename_axis("gene_symbol")

    rng = np.random.default_rng(7)
    n_tcga = 20
    tcga_idx = [f"TCGA-{i:02d}-01" for i in range(n_tcga)]
    tcga_expr = pd.DataFrame(
        {
            "TESTSURF": np.concatenate([np.full(10, 9.0), np.full(10, 5.0)]),  # enriched in LMS
            "CEP55": rng.normal(6.0, 0.5, n_tcga),
            "FAP": rng.normal(5.0, 1.0, n_tcga),
            "COL1A1": rng.normal(6.0, 1.0, n_tcga),
            "CD3D": rng.normal(3.0, 1.0, n_tcga),
            "CD8A": rng.normal(3.0, 1.0, n_tcga),
        },
        index=tcga_idx,
    )
    tcga_clin = pd.DataFrame({"subtype": ["LMS"] * 10 + ["DDLPS"] * 10}, index=tcga_idx)

    n_os = 12
    os_idx = [f"TARGET-{i:02d}-01" for i in range(n_os)]
    os_expr = pd.DataFrame(
        {
            "TESTSURF": np.full(n_os, 6.0),
            "CEP55": np.full(n_os, 5.0),
            "FAP": rng.normal(4.0, 1.0, n_os),
            "COL1A1": rng.normal(5.0, 1.0, n_os),
            "CD3D": rng.normal(2.0, 1.0, n_os),
            "CD8A": rng.normal(2.0, 1.0, n_os),
        },
        index=os_idx,
    )
    os_clin = pd.DataFrame({"PATIENT_ID": [f"P{i}" for i in range(n_os)]}, index=os_idx)

    out = build_part_b_surfaceome_table(
        screen_df,
        ihc_df,
        tcga_expr,
        tcga_clin,
        os_expr,
        os_clin,
        patient_panel_genes={"TESTSURF", "CEP55"},
    )
    cols_lower = [c.lower() for c in out.columns]
    # Zero raw TCGA vs GTEx subtraction & renamed pseudocount ratio columns (no log2fc!).
    assert not any("tcga" in c and ("gtex" in c or "vital" in c or "log2fc" in c) for c in cols_lower)
    assert not any("log2fc" in c for c in cols_lower)
    assert "patient_measured" in out.columns
    assert "patient_validated" not in out.columns
    assert "patient_expressed_in_matched_subtype" in out.columns
    assert "target_os_log2_tpm_p1_diff_vs_vital_max" in out.columns
    assert "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max" in out.columns
    assert "tcga_compartment_class" in out.columns
    assert "target_os_compartment_class" in out.columns
    assert "therapeutic_window_tier_strict_ihc" in out.columns

    ts = out.loc[out["gene_symbol"] == "TESTSURF"].iloc[0]
    assert ts["tcga_matched_depmap_subtype"] == "LMS"
    assert ts["target_os_log2_tpm_p1_diff_vs_vital_max"] == pytest.approx(5.0)
    assert bool(ts["patient_expressed_in_matched_subtype"]) is True
    # Missing IHC -> Moderate_Caution -> adc_primary_screen_pass=True, cart_primary_screen_pass=False!
    assert "adc_eligible" not in out.columns
    assert "cart_eligible" not in out.columns
    assert "cart_tumor_intrinsic_screen_pass" in out.columns
    assert ts["therapeutic_window_tier"] == "Moderate_Caution"
    assert bool(ts["adc_primary_screen_pass"]) is True
    assert bool(ts["cart_primary_screen_pass"]) is False
    assert bool(ts["cart_tumor_intrinsic_screen_pass"]) is False
    # Constant OS vector -> zero std -> spearman NaN -> target_os_compartment_class MUST be indeterminate!
    assert ts["target_os_compartment_class"] == "indeterminate"

    cep = out.loc[out["gene_symbol"] == "CEP55"].iloc[0]
    assert cep["antigen_modality_class"] == "noncanonical_or_intracellular"
    assert bool(cep["adc_primary_screen_pass"]) is False
    assert bool(cep["cart_primary_screen_pass"]) is False
    assert bool(cep["cart_tumor_intrinsic_screen_pass"]) is False
    assert bool(cep["extracellular_access_verified"]) is False


def test_strict_json_and_zero_inf_sanitization(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1.0, np.inf, -np.inf, np.nan], "b": ["x", "y", "z", "w"]})
    clean_df = _sanitize_finite_df(df)
    assert int(np.isinf(clean_df["a"].to_numpy(dtype=np.float64)).sum()) == 0
    assert np.isnan(clean_df["a"].iloc[1])
    assert np.isnan(clean_df["a"].iloc[2])

    out_json = tmp_path / "strict.json"
    _write_strict_json(out_json, {"ok": True, "bad_inf": float("inf"), "bad_nan": float("nan"), "arr": [1, np.float64("inf")]})

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 constant: {token}")

    parsed = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    assert parsed["ok"] is True
    assert parsed["bad_inf"] is None
    assert parsed["bad_nan"] is None
    assert parsed["arr"] == [1, None]
