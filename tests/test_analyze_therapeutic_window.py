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
    _sanitize_finite_df,
    _write_strict_json,
    build_part_b_surfaceome_table,
    classify_compartment,
    classify_therapeutic_window_tier,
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


def test_therapeutic_window_tier_rules_and_missing_ihc_never_safe() -> None:
    # 1. Low RNA + measured Low/Not detected reliable IHC -> Favorable
    res_fav = classify_therapeutic_window_tier(
        vital_max_tpm=1.2,
        vital_median_tpm=0.1,
        hpa_vital_ihc_status="measured",
        hpa_vital_max_level="Not detected",
        hpa_vital_reliable_max_level="Not detected",
        hpa_vital_n_organs_high=0,
    )
    assert res_fav["therapeutic_window_tier"] == "Favorable"
    assert res_fav["rna_risk_flag"] == "Low"
    assert res_fav["ihc_risk_flag"] == "Low"

    # 2. Low RNA + MISSING IHC -> MUST be Moderate_Caution (NEVER Favorable!)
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

    # 3. High RNA (>=20 TPM) -> High_Vital_Organ_Risk even if IHC missing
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

    # 4. Low RNA + reliable High IHC -> High_Vital_Organ_Risk
    res_high_ihc = classify_therapeutic_window_tier(
        vital_max_tpm=2.0,
        vital_median_tpm=0.5,
        hpa_vital_ihc_status="measured",
        hpa_vital_max_level="High",
        hpa_vital_reliable_max_level="High",
        hpa_vital_n_organs_high=1,
    )
    assert res_high_ihc["therapeutic_window_tier"] == "High_Vital_Organ_Risk"
    assert res_high_ihc["ihc_risk_flag"] == "High"

    # 5. Low RNA + Uncertain-only High IHC (single organ) -> Moderate_Caution
    res_unc = classify_therapeutic_window_tier(
        vital_max_tpm=1.5,
        vital_median_tpm=0.2,
        hpa_vital_ihc_status="measured",
        hpa_vital_max_level="High",
        hpa_vital_reliable_max_level="missing",
        hpa_vital_n_organs_high=1,
    )
    assert res_unc["therapeutic_window_tier"] == "Moderate_Caution"
    assert res_unc["ihc_risk_flag"] == "Moderate"


def test_hpa_normal_ihc_reliability_and_unmeasured(tmp_path: Path) -> None:
    ihc_zip = tmp_path / "normal_ihc.tsv.zip"
    df_ihc = pd.DataFrame(
        [
            # GENE1: High only in Uncertain, Low in Supported
            {"Gene name": "GENE1", "Tissue": "Heart muscle", "Cell type": "myocytes", "Level": "High", "Reliability": "Uncertain"},
            {"Gene name": "GENE1", "Tissue": "Liver", "Cell type": "hepatocytes", "Level": "Low", "Reliability": "Supported"},
            # GENE2: Only Not representative / NaN -> must NOT appear as measured
            {"Gene name": "GENE2", "Tissue": "Liver", "Cell type": "hepatocytes", "Level": "Not representative", "Reliability": "Approved"},
            # Non-vital tissue ignored
            {"Gene name": "GENE3", "Tissue": "Testis", "Cell type": "sperm", "Level": "High", "Reliability": "Enhanced"},
        ]
    )
    _write_tsv_zip(ihc_zip, "normal_ihc_data.tsv", df_ihc)

    out = summarize_hpa_normal_ihc(ihc_zip)
    assert "GENE1" in out.index
    assert out.loc["GENE1", "hpa_vital_max_level"] == "High"
    assert out.loc["GENE1", "hpa_vital_max_reliability"] == "Uncertain"
    assert out.loc["GENE1", "hpa_vital_reliable_max_level"] == "Low"
    assert out.loc["GENE1", "hpa_vital_reliable_max_reliability"] == "Supported"
    assert "GENE2" not in out.index
    assert "GENE3" not in out.index

    defaults = missing_ihc_defaults()
    assert defaults["hpa_vital_max_level"] == "missing"
    assert defaults["hpa_vital_max_reliability"] == "unmeasured"


def test_hpa_surfaceome_tiering(tmp_path: Path) -> None:
    pa_zip = tmp_path / "proteinatlas.tsv.zip"
    sub_zip = tmp_path / "subcellular.tsv.zip"

    pa_df = pd.DataFrame(
        [
            {"Gene": "LRRC15", "Ensembl": "ENSG1", "Protein class": "Predicted membrane proteins", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "LRRC15"},
            {"Gene": "CD276", "Ensembl": "ENSG2", "Protein class": "CD markers, Predicted membrane proteins", "Secretome location": "", "Reliability (IH)": "Supported", "Gene description": "B7-H3"},
            {"Gene": "TP53", "Ensembl": "ENSG3", "Protein class": "Transcription factors", "Secretome location": "", "Reliability (IH)": "Enhanced", "Gene description": "p53"},
        ]
    )
    sub_df = pd.DataFrame(
        [
            {"Gene name": "LRRC15", "Reliability": "Supported", "Main location": "Plasma membrane", "Additional location": ""},
            {"Gene name": "TP53", "Reliability": "Enhanced", "Main location": "Nucleoplasm", "Additional location": ""},
        ]
    )
    _write_tsv_zip(pa_zip, "proteinatlas.tsv", pa_df)
    _write_tsv_zip(sub_zip, "subcellular_location.tsv", sub_df)

    surf = load_hpa_surfaceome_annotations(pa_zip, sub_zip)
    assert surf.loc["LRRC15", "surface_evidence_tier"] == "validated_plasma_membrane"
    assert bool(surf.loc["LRRC15", "in_strict_hpa_surfaceome"]) is True
    assert surf.loc["CD276", "surface_evidence_tier"] == "predicted_membrane_only"
    assert bool(surf.loc["CD276", "in_strict_hpa_surfaceome"]) is True
    assert surf.loc["TP53", "surface_evidence_tier"] == "non_surface"
    assert bool(surf.loc["TP53", "in_strict_hpa_surfaceome"]) is False


def test_depmap_loader_excludes_ach001275_and_deduplicates_patient(tmp_path: Path) -> None:
    model_csv = tmp_path / "Model.csv"
    expr_csv = tmp_path / "expr.csv"

    pd.DataFrame(
        [
            {"ModelID": "ACH-001275", "PatientID": "PT-BAD", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            {"ModelID": "ACH-OS1", "PatientID": "PT-OS1", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            # Duplicate patient for OS -> lowest missingness must be retained.
            {"ModelID": "ACH-OS2A", "PatientID": "PT-OS2", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            {"ModelID": "ACH-OS2B", "PatientID": "PT-OS2", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "Osteosarcoma", "OncotreeSubtype": "Osteosarcoma"},
            {"ModelID": "ACH-MP1", "PatientID": "PT-MP1", "OncotreeLineage": "Peripheral Nervous System", "OncotreePrimaryDisease": "Nerve Sheath Tumor", "OncotreeSubtype": "Malignant Peripheral Nerve Sheath Tumor"},
        ]
    ).to_csv(model_csv, index=False)

    pd.DataFrame(
        [
            {"Unnamed: 0": "ACH-001275", "CD99 (4267)": 8.0, "FGFR4 (2264)": 7.0},
            {"Unnamed: 0": "ACH-OS1", "CD99 (4267)": 3.0, "FGFR4 (2264)": 1.0},
            {"Unnamed: 0": "ACH-OS2A", "CD99 (4267)": 2.0, "FGFR4 (2264)": np.nan},  # higher missingness
            {"Unnamed: 0": "ACH-OS2B", "CD99 (4267)": 2.5, "FGFR4 (2264)": 1.2},     # kept
            {"Unnamed: 0": "ACH-MP1", "CD99 (4267)": 4.0, "FGFR4 (2264)": 0.5},
        ]
    ).to_csv(expr_csv, index=False)

    expr_df, subtype_models, qc = load_depmap_sarcoma_expression(model_csv, expr_csv)
    assert "ACH-001275" not in subtype_models["OS"]
    assert "ACH-001275" not in expr_df.index
    assert qc["ach_001275_excluded_from_os"] is True
    assert subtype_models["OS"] == ["ACH-OS1", "ACH-OS2B"]
    assert subtype_models["MPNST"] == ["ACH-MP1"]


def test_classify_compartment_caf_immune_tumor_intrinsic_mixed() -> None:
    assert classify_compartment(depmap_best_median_log2tpm=5.5, rho_caf=0.10, rho_immune=0.05) == "tumor_intrinsic"
    assert classify_compartment(depmap_best_median_log2tpm=0.5, rho_caf=0.72, rho_immune=0.25) == "caf_stroma_enriched"
    # Even with moderate pure-tumor expression (mesenchymal sarcoma lines), strong CAF correlation (>=0.50) flags CAF/stroma.
    assert classify_compartment(depmap_best_median_log2tpm=4.0, rho_caf=0.61, rho_immune=0.25) == "caf_stroma_enriched"
    assert classify_compartment(depmap_best_median_log2tpm=0.2, rho_caf=0.20, rho_immune=0.78) == "immune_microenv_enriched"
    assert classify_compartment(depmap_best_median_log2tpm=4.2, rho_caf=0.47, rho_immune=0.15) == "mixed"
    assert classify_compartment(depmap_best_median_log2tpm=5.0, rho_caf=np.nan, rho_immune=np.nan, patient_measured=False) == "not_in_patient_panel"


def test_part_b_zero_raw_tcga_rsem_minus_gtex_tpm_subtraction() -> None:
    """Verify TCGA-SARC never emits cross-platform log2FC/diff vs GTEx TPM, while TARGET-OS does."""
    screen_df = pd.DataFrame(
        {
            "is_clinical_positive_control": [True],
            "depmap_pan_sarcoma_median_log2tpm": [5.0],
            "depmap_best_subtype": ["OS"],
            "depmap_best_subtype_median_log2tpm": [6.0],
            "depmap_best_subtype_frac_tpm_ge_10": [0.9],
            "depmap_best_subtype_log2fc_vs_vital_max": [5.0],
            "depmap_best_subtype_log2fc_vs_vital_median": [5.8],
            "vital_max_tpm": [1.0],
            "vital_median_tpm": [0.1],
            "vital_max_organ": ["Lung"],
            "nonvital_max_tpm": [2.0],
            "nonvital_max_organ": ["Testis"],
            "gi_skin_max_tpm": [0.5],
            "surface_evidence_tier": ["validated_plasma_membrane"],
            "in_strict_hpa_surfaceome": [True],
            "is_validated_plasma_membrane": [True],
            "is_plasma_membrane_main": [True],
            "is_plasma_membrane_additional": [False],
            "subcellular_reliability": ["Supported"],
            "is_predicted_membrane": [True],
            "is_cd_marker": [False],
            "secretome_location": [""],
            "protein_class": ["Predicted membrane proteins"],
            "depmap_surface_screen_score": [9.5],
        },
        index=pd.Index(["TESTSURF"], name="gene_symbol"),
    )
    ihc_df = pd.DataFrame(columns=list(missing_ihc_defaults().keys())).rename_axis("gene_symbol")

    rng = np.random.default_rng(7)
    n_tcga = 20
    tcga_idx = [f"TCGA-{i:02d}-01" for i in range(n_tcga)]
    tcga_expr = pd.DataFrame(
        {
            "TESTSURF": rng.normal(8.0, 1.0, n_tcga),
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
        patient_panel_genes={"TESTSURF"},
    )
    cols_lower = [c.lower() for c in out.columns]
    # Forbidden: any TCGA vs GTEx / vital-organ difference or fold-change column.
    assert not any("tcga" in c and ("gtex" in c or "vital" in c or "log2fc" in c) for c in cols_lower)
    # Required: within-TCGA-SARC enrichment & prevalence columns.
    assert "tcga_sarc_best_subtype_enrichment_log2" in out.columns
    assert "tcga_sarc_best_subtype_pct_gt_cohort_median" in out.columns
    assert "tcga_sarc_best_subtype_pct_gt_cohort_q75" in out.columns
    # Required: TARGET-OS matched log2(TPM+1) vs GTEx vital max (= 6.0 - log2(1+1) = 5.0).
    assert out.loc[out["gene_symbol"] == "TESTSURF", "target_os_log2fc_vs_vital_max"].iloc[0] == pytest.approx(5.0)
    # Missing IHC must prevent Favorable even for TESTSURF.
    assert out.loc[out["gene_symbol"] == "TESTSURF", "therapeutic_window_tier"].iloc[0] == "Moderate_Caution"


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
