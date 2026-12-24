"""Unit tests for Step 2 preprocessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sarcoma_drug_discovery.preprocess import (
    aggregate_prism_compounds,
    build_cohorts,
    enrich_prism_meta_with_repurposing_hub,
    extract_broad_core_id,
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
    long_name = (
        "Undifferentiated Pleomorphic Sarcoma/Malignant Fibrous Histiocytoma/"
        "High-Grade Spindle Cell Sarcoma"
    )
    short = slugify_subtype(long_name)
    assert len(short) <= 48
    assert not short.endswith("_")


def test_extract_broad_core_id() -> None:
    assert extract_broad_core_id("BRD:BRD-K03243820-001-23-8") == "BRD-K03243820"
    assert extract_broad_core_id("BRD-K03243820-001-25-3") == "BRD-K03243820"
    assert extract_broad_core_id("not_a_broad_id") == ""


def test_normalize_drug_name_strips_salts() -> None:
    assert normalize_drug_name("Doxorubicin Hydrochloride") == "doxorubicin"
    assert normalize_drug_name("Imatinib mesylate") == "imatinib"
    assert normalize_drug_name("Drug-X HCl monohydrate") == "drug-x"
    assert normalize_drug_name("Talazoparib tosilate") == "talazoparib"
    assert normalize_drug_name("Niraparib tosilate hydrate") == "niraparib"
    assert normalize_drug_name("Eribulin mesilate") == "eribulin"
    assert normalize_drug_name("Eltrombopag olamine") == "eltrombopag"
    assert normalize_drug_name("Pitavastatin calcium") == "pitavastatin"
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


def test_prism_24q2_aliases_and_repurposing_hub_backfill() -> None:
    mat = pd.DataFrame(
        {
            "BRD:BRD-K00104124-001-01-9": [-1.2, -0.1],
            "BRD:BRD-K99999999-001-01-1": [-0.5, 0.2],
        },
        index=["ACH-1", "ACH-2"],
    )
    meta_24q2 = pd.DataFrame(
        [
            {
                "screen": "REP.300",
                "dose": 2.5,
                "repurposing_target": "FGFR1, FGFR2",
                "MOA": "FGFR inhibitor",
                "IDs": "BRD:BRD-K00104124-001-01-9",
                "Drug.Name": "PEMIGATINIB",
                "Synonyms": "PEMIGATINIB",
            },
            {
                "screen": "REP.1M",
                "dose": 2.5,
                "repurposing_target": "",
                "MOA": "",
                "IDs": "BRD:BRD-K99999999-001-01-1",
                "Drug.Name": "SAMPLE_ALIAS",
                "Synonyms": "SAMPLE_ALIAS",
            },
        ]
    )
    agg_mat, agg_meta, stats = aggregate_prism_compounds(mat, meta_24q2)
    assert stats["n_prism_unmatched_features"] == 0
    assert set(agg_mat.columns) == {"BRD-K00104124-001-01-9", "BRD-K99999999-001-01-1"}

    hub_samples = pd.DataFrame(
        [
            {
                "broad_id": "BRD-K00104124-001-01-9",
                "pert_iname": "pemigatinib",
                "smiles": "CCC",
                "InChIKey": "IK-PEMI",
                "pubchem_cid": "86705695",
            },
            {
                "broad_id": "BRD-K99999999-001-01-1",
                "pert_iname": "imatinib",
                "smiles": "DDD",
                "InChIKey": "IK-IMA",
                "pubchem_cid": "5291",
            },
        ]
    )
    hub_drugs = pd.DataFrame(
        [
            {
                "pert_iname": "pemigatinib",
                "clinical_phase": "Launched",
                "moa": "should not overwrite",
                "target": "should not overwrite",
                "disease_area": "oncology",
                "indication": "cholangiocarcinoma",
            },
            {
                "pert_iname": "imatinib",
                "clinical_phase": "Launched",
                "moa": "BCR-ABL inhibitor",
                "target": "ABL1, KIT",
                "disease_area": "oncology",
                "indication": "CML, GIST",
            },
        ]
    )
    enriched, hub_stats = enrich_prism_meta_with_repurposing_hub(
        agg_meta, hub_drugs_df=hub_drugs, hub_samples_df=hub_samples
    )
    assert hub_stats["n_hub_sample_hits"] == 2
    assert hub_stats["n_hub_drug_hits"] == 2
    assert hub_stats["n_hub_phase_filled"] == 2
    assert hub_stats["n_hub_inchikey_filled"] == 2

    pemi = enriched[enriched["broad_id"] == "BRD-K00104124-001-01-9"].iloc[0]
    assert pemi["clinical_phase_raw"] == "Launched"
    assert pemi["indication"] == "cholangiocarcinoma"
    assert pemi["inchikey"] == "IK-PEMI"
    # Existing non-empty moa/target must NOT be overwritten
    assert pemi["moa"] == "FGFR inhibitor"
    assert pemi["target"] == "FGFR1, FGFR2"

    ima = enriched[enriched["broad_id"] == "BRD-K99999999-001-01-1"].iloc[0]
    assert ima["clinical_phase_raw"] == "Launched"
    assert ima["moa"] == "BCR-ABL inhibitor"
    assert ima["target"] == "ABL1, KIT"


def test_aggregate_prism_collapses_distinct_batch_broad_ids_and_salts() -> None:
    mat = pd.DataFrame(
        {
            "BRD:BRD-K03243820-001-23-8": [-1.0, -2.0],
            "BRD:BRD-K03243820-001-25-3": [-3.0, -4.0],
            "BRD:BRD-A11111111-001-01-1": [-0.5, -0.5],
            "BRD:BRD-A11111111-002-02-2": [-1.5, -2.5],
        },
        index=["M1", "M2"],
    )
    meta = pd.DataFrame(
        [
            {
                "IDs": "BRD:BRD-K03243820-001-23-8",
                "Drug.Name": "TRIFLURIDINE",
                "MOA": "TYMS inhibitor",
                "repurposing_target": "TYMS",
            },
            {
                "IDs": "BRD:BRD-K03243820-001-25-3",
                "Drug.Name": "TRIFLURIDINE",
                "MOA": "TYMS inhibitor",
                "repurposing_target": "TYMS",
            },
            {
                "IDs": "BRD:BRD-A11111111-001-01-1",
                "Drug.Name": "Pitavastatin",
                "MOA": "HMGCR inhibitor",
                "repurposing_target": "HMGCR",
            },
            {
                "IDs": "BRD:BRD-A11111111-002-02-2",
                "Drug.Name": "Pitavastatin calcium",
                "MOA": "HMGCR inhibitor",
                "repurposing_target": "HMGCR",
            },
        ]
    )
    # Use a 2nd unnamed compound with same core ID to confirm core-ID collapse too.
    mat["BRD:BRD-K55555555-001-01-1"] = [0.2, 0.4]
    mat["BRD:BRD-K55555555-002-02-2"] = [0.6, 0.8]
    meta = pd.concat(
        [
            meta,
            pd.DataFrame(
                [
                    {"IDs": "BRD:BRD-K55555555-001-01-1", "Drug.Name": "", "MOA": "", "repurposing_target": ""},
                    {"IDs": "BRD:BRD-K55555555-002-02-2", "Drug.Name": "", "MOA": "", "repurposing_target": ""},
                ]
            ),
        ],
        ignore_index=True,
    )
    agg_mat, agg_meta, stats = aggregate_prism_compounds(mat, meta)
    assert stats["n_prism_features_before"] == 6
    assert stats["n_prism_duplicates_collapsed"] >= 2
    assert len(agg_meta[agg_meta["drug_name_norm"] == "trifluridine"]) == 1
    tri_key = agg_meta.loc[agg_meta["drug_name_norm"] == "trifluridine", "compound_key"].iloc[0]
    assert agg_mat.loc["M1", tri_key] == -2.0
    assert agg_mat.loc["M2", tri_key] == -3.0
    assert agg_meta.loc[agg_meta["compound_key"] == tri_key, "n_aggregated_entries"].iloc[0] == 2


