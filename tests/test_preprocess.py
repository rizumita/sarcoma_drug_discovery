"""Unit tests for Step 2 preprocessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sarcoma_drug_discovery.preprocess import (
    aggregate_prism_compounds,
    build_cohorts,
    normalize_drug_name,
    parse_gene_column,
    run_preprocess,
    slugify_subtype,
)
from tests.conftest import build_test_config


def test_slugify_subtype() -> None:
    assert slugify_subtype("Soft Tissue Sarcoma, NOS") == "soft_tissue_sarcoma_nos"
    assert slugify_subtype("  Ewing / PNET  ") == "ewing_pnet"
    assert slugify_subtype("!!!") == "unknown"


def test_normalize_drug_name_strips_salts() -> None:
    assert normalize_drug_name("Doxorubicin Hydrochloride") == "doxorubicin"
    assert normalize_drug_name("Imatinib mesylate") == "imatinib"
    assert normalize_drug_name("Drug-X HCl monohydrate") == "drug-x"
    assert normalize_drug_name(None) == ""


def test_parse_gene_column() -> None:
    assert parse_gene_column("CDK4 (1019)") == ("CDK4", "1019")
    assert parse_gene_column("fli1") == ("FLI1", None)


def test_cohorts_and_modality_independent_filtering(mock_workspace) -> None:
    root, cfg, _ = mock_workspace
    summary = run_preprocess(cfg, root)
    cohorts = summary["cohorts"]

    # Excluded 2 Non-Cancerous models
    assert cohorts["excluded_non_cancer_or_type"] == 2
    # Non-sarcoma solid tumor controls only (Myeloid/Lymphoid/Fibroblast excluded)
    assert cohorts["crispr"]["n_control"] == 25
    assert cohorts["prism"]["n_control"] == 25

    # Osteosarcoma has 5 lines in CRISPR (kept) and 3 in PRISM (dropped)
    assert "osteosarcoma" in cohorts["crispr"]["subtypes"]
    assert "osteosarcoma" not in cohorts["prism"]["subtypes"]
    assert "osteosarcoma" in cohorts["prism"]["dropped_subtypes"]
    # Liposarcoma has 2 lines -> dropped in both
    assert "liposarcoma" not in cohorts["crispr"]["subtypes"]

    # PatientID duplicate detected
    assert cohorts["crispr"]["patient_duplicates_sarcoma"] == 1

    # PRISM batch deduplication collapsed 2 palbociclib batches -> 1
    agg = summary["prism_aggregation"]
    assert agg["n_prism_duplicates_collapsed"] == 1


def test_patient_deduplication_is_deterministic(mock_workspace) -> None:
    root, _, _ = mock_workspace
    cfg = build_test_config(deduplicate_by_patient=True)
    summary = run_preprocess(cfg, root)
    ewing_ids = summary["cohorts"]["crispr"]["subtypes"]["ewing_sarcoma"]["model_ids"]
    # ACH-EW1 had 3 extra NaNs so ACH-EW2 must be kept instead of ACH-EW1
    assert "ACH-EW2" in ewing_ids
    assert "ACH-EW1" not in ewing_ids
    assert len(ewing_ids) == 5


def test_aggregate_prism_uses_exact_match_and_keeps_withdrawn() -> None:
    mat = pd.DataFrame(
        {
            "BRD-1::A": [-1.0, -2.0],
            "BRD-1::B": [-3.0, -4.0],
            "PARTIAL_NAME": [0.5, 0.5],  # must NOT substring-match "NAME"
        },
        index=["M1", "M2"],
    )
    meta = pd.DataFrame(
        [
            {
                "column_name": "BRD-1::A",
                "broad_id": "BRD-1",
                "name": "drugA",
                "moa": "inhibitor",
                "target": "CDK4",
                "clinical_phase": "Launched",
            },
            {
                "column_name": "BRD-1::B",
                "broad_id": "BRD-1",
                "name": "drugA",
                "moa": "inhibitor",
                "target": "CDK4",
                "clinical_phase": "Withdrawn",
            },
            {
                "column_name": "EXACT_NAME",
                "broad_id": "BRD-2",
                "name": "NAME",
                "moa": "inhibitor",
                "target": "T1",
                "clinical_phase": "Phase 1",
            },
        ]
    )
    agg_mat, agg_meta, stats = aggregate_prism_compounds(mat, meta)
    assert stats["n_prism_duplicates_collapsed"] == 1
    assert stats["n_prism_unmatched_features"] == 1
    assert agg_mat.loc["M1", "BRD-1"] == -2.0
    assert agg_mat.loc["M2", "BRD-1"] == -3.0
    row_brd1 = agg_meta[agg_meta["compound_key"] == "BRD-1"].iloc[0]
    assert row_brd1["clinical_phase_raw"] == "Withdrawn"
    assert "PARTIAL_NAME" in agg_mat.columns
    row_partial = agg_meta[agg_meta["compound_key"] == "PARTIAL_NAME"].iloc[0]
    assert row_partial["broad_id"] == ""


def test_build_cohorts_handles_empty_model_type_filter(tmp_path: Path) -> None:
    model_df = pd.DataFrame(
        [
            {"ModelID": f"S{i}", "OncotreeLineage": "Bone", "OncotreePrimaryDisease": "OS", "OncotreeSubtype": "OS", "DepmapModelType": "OS"}
            for i in range(5)
        ]
        + [
            {"ModelID": f"C{i}", "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "LUAD", "OncotreeSubtype": "LUAD", "DepmapModelType": "LUAD"}
            for i in range(5)
        ]
    )
    mat = pd.DataFrame({"G1": [0.0] * 10}, index=[f"S{i}" for i in range(5)] + [f"C{i}" for i in range(5)])
    cfg = build_test_config(min_samples_sarcoma=5, min_samples_control=5)
    cohorts = build_cohorts(model_df, mat, mat, cfg)
    assert cohorts["crispr"]["n_sarcoma_total"] == 5
    assert cohorts["crispr"]["n_control"] == 5
