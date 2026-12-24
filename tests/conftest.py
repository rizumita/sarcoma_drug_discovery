"""Shared synthetic mock dataset fixtures for unit and E2E tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sarcoma_drug_discovery.config import PipelineConfig


def build_test_config(
    *,
    enable_chembl_api: bool = False,
    enable_kegg_api: bool = False,
    deduplicate_by_patient: bool = False,
    min_samples_sarcoma: int = 5,
    min_samples_control: int = 20,
    fdr_threshold: float = 0.05,
    prism_mean_diff_max: float = -0.5,
) -> PipelineConfig:
    """Create a PipelineConfig tailored for fast deterministic mock tests."""
    return PipelineConfig.model_validate(
        {
            "random_seed": 42,
            "cohort": {
                "min_samples_sarcoma": min_samples_sarcoma,
                "min_samples_control": min_samples_control,
                "deduplicate_by_patient": deduplicate_by_patient,
            },
            "statistics": {
                "fdr_threshold": fdr_threshold,
                "api_lookup_fdr_threshold": 0.1,
                "exploratory_p_threshold": 0.05,
                "crispr": {
                    "sarcoma_mean_max": -0.5,
                    "control_mean_min": -0.3,
                    "mean_diff_max": -0.2,
                    "dependent_score_threshold": -0.5,
                    "min_dependent_lines": 2,
                },
                "prism": {
                    "mean_diff_max": prism_mean_diff_max,
                    "control_median_min": -1.5,
                },
            },
            "approval": {
                "reference_csv": "data/reference/pmda_approved.csv",
                "enable_chembl_api": enable_chembl_api,
                "enable_kegg_api": enable_kegg_api,
                "api_timeout_seconds": 2.0,
                "api_rate_limit_sleep_seconds": 0.0,
                "cache_path": "data/cache/drug_approval_cache.json",
                "cache_ttl_days": 30,
            },
        }
    )


def create_mock_workspace(
    root: Path,
    *,
    zero_hits: bool = False,
    include_reference: bool = True,
) -> dict[str, Any]:
    """Populate a synthetic DepMap/PRISM workspace covering key edge cases."""
    raw_dir = root / "data" / "raw"
    ref_dir = root / "data" / "reference"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    # Models:
    # - 6 Ewing Sarcoma (2 share PatientID PAT_DUP_1)
    # - 5 Osteosarcoma (all in CRISPR, only 3 in PRISM -> modality-independent filter check)
    # - 2 Liposarcoma (< min_samples_sarcoma=5 -> dropped subtype)
    # - 25 Solid tumor controls (Lung, Breast, Colon)
    # - 2 Non-Cancerous (Soft Tissue lineage -> MUST be excluded)
    # - 3 Myeloid blood cancers (MUST be excluded from control)
    # - 1 Fibroblast lineage (MUST be excluded from control)
    rows: list[dict[str, str]] = []
    ewing_ids = [f"ACH-EW{i}" for i in range(1, 7)]
    for i, mid in enumerate(ewing_ids, start=1):
        pid = "PAT_DUP_1" if i in (1, 2) else f"PAT_EW_{i}"
        rows.append(
            {
                "ModelID": mid,
                "PatientID": pid,
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Ewing Sarcoma",
            }
        )

    osteo_ids = [f"ACH-OS{i}" for i in range(1, 6)]
    for i, mid in enumerate(osteo_ids, start=1):
        rows.append(
            {
                "ModelID": mid,
                "PatientID": f"PAT_OS_{i}",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Osteosarcoma",
                "OncotreeSubtype": "Osteosarcoma",
            }
        )

    lipo_ids = ["ACH-LP1", "ACH-LP2"]
    for i, mid in enumerate(lipo_ids, start=1):
        rows.append(
            {
                "ModelID": mid,
                "PatientID": f"PAT_LP_{i}",
                "OncotreeLineage": "Soft Tissue",
                "OncotreePrimaryDisease": "Liposarcoma",
                "OncotreeSubtype": "Dedifferentiated Liposarcoma",
            }
        )

    ctrl_ids = [f"ACH-CT{i:02d}" for i in range(1, 26)]
    lineages = ["Lung", "Breast", "Colon"]
    for i, mid in enumerate(ctrl_ids, start=1):
        rows.append(
            {
                "ModelID": mid,
                "PatientID": f"PAT_CT_{i}",
                "OncotreeLineage": lineages[i % len(lineages)],
                "OncotreePrimaryDisease": f"{lineages[i % len(lineages)]} Carcinoma",
                "OncotreeSubtype": "Adenocarcinoma",
            }
        )

    # Excluded non-cancer & non-solid tumor models
    rows.extend(
        [
            {
                "ModelID": "ACH-NC1",
                "PatientID": "PAT_NC_1",
                "OncotreeLineage": "Soft Tissue",
                "OncotreePrimaryDisease": "Non-Cancerous",
                "OncotreeSubtype": "Normal",
            },
            {
                "ModelID": "ACH-NC2",
                "PatientID": "PAT_NC_2",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Non-Cancerous",
                "OncotreeSubtype": "Normal",
            },
            {
                "ModelID": "ACH-BL1",
                "PatientID": "PAT_BL_1",
                "OncotreeLineage": "Myeloid",
                "OncotreePrimaryDisease": "AML",
                "OncotreeSubtype": "AML",
            },
            {
                "ModelID": "ACH-BL2",
                "PatientID": "PAT_BL_2",
                "OncotreeLineage": "Lymphoid",
                "OncotreePrimaryDisease": "ALL",
                "OncotreeSubtype": "ALL",
            },
            {
                "ModelID": "ACH-FB1",
                "PatientID": "PAT_FB_1",
                "OncotreeLineage": "Fibroblast",
                "OncotreePrimaryDisease": "Normal",
                "OncotreeSubtype": "Fibroblast",
            },
        ]
    )

    model_df = pd.DataFrame(rows)
    model_df.to_csv(raw_dir / "Model.csv", index=False)

    # CRISPR matrix (rows = ModelID, cols = genes)
    crispr_models = ewing_ids + osteo_ids + lipo_ids + ctrl_ids + ["ACH-NC1", "ACH-BL1"]
    n_c = len(crispr_models)
    crispr_data: dict[str, np.ndarray] = {}

    # Common essential (strongly negative everywhere -> MUST be excluded before FDR)
    crispr_data["RPL5 (6125)"] = rng.normal(-1.8, 0.1, n_c)
    crispr_data["POLR2A (5430)"] = rng.normal(-1.9, 0.1, n_c)

    # Priority sarcoma targets: CDK4, MDM2, FLI1
    sarcoma_mask = np.array([m in (ewing_ids + osteo_ids + lipo_ids) for m in crispr_models])
    ewing_mask = np.array([m in ewing_ids for m in crispr_models])
    if zero_hits:
        crispr_data["CDK4 (1019)"] = rng.normal(-0.05, 0.15, n_c)
        crispr_data["MDM2 (4193)"] = rng.normal(-0.05, 0.15, n_c)
        crispr_data["FLI1 (2313)"] = rng.normal(-0.05, 0.15, n_c)
    else:
        crispr_data["CDK4 (1019)"] = np.where(
            sarcoma_mask, rng.normal(-1.05, 0.08, n_c), rng.normal(-0.05, 0.08, n_c)
        )
        crispr_data["MDM2 (4193)"] = np.where(
            sarcoma_mask, rng.normal(-0.95, 0.08, n_c), rng.normal(-0.08, 0.08, n_c)
        )
        crispr_data["FLI1 (2313)"] = np.where(
            ewing_mask, rng.normal(-1.25, 0.07, n_c), rng.normal(-0.02, 0.08, n_c)
        )

    # Noise genes
    for g_idx in range(1, 10):
        crispr_data[f"NOISE{g_idx} ({9000 + g_idx})"] = rng.normal(0.0, 0.2, n_c)

    # Edge cases: constant zero-variance gene and all-NaN gene
    crispr_data["CONST0 (8001)"] = np.zeros(n_c)
    crispr_data["ALLNAN (8002)"] = np.full(n_c, np.nan)

    # Introduce higher missingness on ACH-EW1 so ACH-EW2 wins deterministic patient dedup
    crispr_df = pd.DataFrame(crispr_data, index=crispr_models)
    crispr_df.index.name = "ModelID"
    crispr_df.loc["ACH-EW1", ["NOISE1 (9001)", "NOISE2 (9002)", "NOISE3 (9003)"]] = np.nan
    crispr_df.to_csv(raw_dir / "CRISPRGeneEffect.csv")

    pd.DataFrame({"Gene": ["RPL5 (6125)", "POLR2A (5430)"]}).to_csv(
        raw_dir / "CRISPRInferredCommonEssentials.csv", index=False
    )

    # PRISM matrix (features x models orientation to test auto-transpose!)
    # Only 3 osteosarcoma lines present so osteosarcoma fails n>=5 in PRISM while passing in CRISPR.
    prism_models = ewing_ids + osteo_ids[:3] + lipo_ids + ctrl_ids + ["ACH-NC2", "ACH-BL2"]
    n_p = len(prism_models)
    p_sarc = np.array([m in (ewing_ids + osteo_ids[:3] + lipo_ids) for m in prism_models])

    def _sig_drug(base_s: float = -1.6, base_c: float = 0.0, sd: float = 0.15) -> np.ndarray:
        if zero_hits:
            return rng.normal(0.0, 0.2, n_p)
        return np.where(p_sarc, rng.normal(base_s, sd, n_p), rng.normal(base_c, sd, n_p))

    prism_rows = {
        "BRD-CDK4INH::batch1": _sig_drug(-1.5, 0.0, 0.12),
        "BRD-CDK4INH::batch2": _sig_drug(-1.7, 0.02, 0.12),  # duplicate batch -> median aggregated
        "BRD-AGON::1": _sig_drug(-1.4, 0.0, 0.12),           # agonist MoA -> NOT Tier 1
        "BRD-DOXO::1": _sig_drug(-1.3, 0.0, 0.12),           # known sarcoma standard -> Tier 2a
        "BRD-OTHER::1": _sig_drug(-1.2, 0.0, 0.12),          # approved non-oncology -> Tier 2b
        "BRD-TOPICAL::1": _sig_drug(-1.8, 0.0, 0.10),        # topical -> flagged non-systemic
        "BRD-WITHDRAWN::1": _sig_drug(-2.0, 0.0, 0.10),      # withdrawn -> MUST be excluded
        "BRD-PANTOX::1": rng.normal(-2.5, 0.1, n_p),         # pan-toxic control median < -1.5
        "BRD-PH3::1": _sig_drug(-1.1, 0.0, 0.12),            # Phase 3 -> Tier 3 (unless API promoted)
        "BRD-PH1::1": _sig_drug(-1.0, 0.0, 0.12),            # Phase 1 -> Tier 4
        "BRD-CONST::1": np.zeros(n_p),                       # zero variance
        "BRD-NAN::1": np.full(n_p, np.nan),                  # all NaN
        "BRD-NOISE::1": rng.normal(0.0, 0.25, n_p),          # non-significant noise
        "BRD-NOISE::2": rng.normal(0.1, 0.25, n_p),          # resistant direction
    }
    prism_mat = pd.DataFrame(prism_rows, index=prism_models).transpose()
    prism_mat.index.name = "column_name"
    prism_mat.to_csv(raw_dir / "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv")

    prism_meta = pd.DataFrame(
        [
            {
                "column_name": "BRD-CDK4INH::batch1",
                "broad_id": "BRD-CDK4INH",
                "name": "palbociclib",
                "moa": "CDK inhibitor",
                "target": "CDK4, CDK6",
                "clinical_phase": "Launched",
                "indication": "breast cancer",
                "inchikey": "AHJRHEGDXFFMBM-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-CDK4INH::batch2",
                "broad_id": "BRD-CDK4INH",
                "name": "palbociclib",
                "moa": "CDK inhibitor",
                "target": "CDK4, CDK6",
                "clinical_phase": "Launched",
                "indication": "breast cancer",
                "inchikey": "AHJRHEGDXFFMBM-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-AGON::1",
                "broad_id": "BRD-AGON",
                "name": "fakeagonist",
                "moa": "MDM2 agonist",
                "target": "MDM2",
                "clinical_phase": "Launched",
                "indication": "cardiovascular disease",
                "inchikey": "AAAAAAAAAAAAAAAAAA-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-DOXO::1",
                "broad_id": "BRD-DOXO",
                "name": "doxorubicin hydrochloride",
                "moa": "topoisomerase inhibitor",
                "target": "TOP2A",
                "clinical_phase": "Launched",
                "indication": "sarcoma, lymphoma",
                "inchikey": "AOJJSUZBOXZQNB-TZSSRYMLSA-N",
            },
            {
                "column_name": "BRD-OTHER::1",
                "broad_id": "BRD-OTHER",
                "name": "calmab",
                "moa": "unknown modulator",
                "target": "GENE_X",
                "clinical_phase": "Launched",
                "indication": "hypertension",
                "inchikey": "BBBBBBBBBBBBBBBBBB-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-TOPICAL::1",
                "broad_id": "BRD-TOPICAL",
                "name": "chlorhexidine",
                "moa": "antiseptic",
                "target": "MEMBRANE",
                "clinical_phase": "Launched",
                "indication": "topical skin disinfection",
                "inchikey": "CCCCCCCCCCCCCCCCCC-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-WITHDRAWN::1",
                "broad_id": "BRD-WITHDRAWN",
                "name": "oldtoxicdrug",
                "moa": "CDK inhibitor",
                "target": "CDK4",
                "clinical_phase": "Withdrawn",
                "indication": "arthritis",
                "inchikey": "DDDDDDDDDDDDDDDDDD-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-PANTOX::1",
                "broad_id": "BRD-PANTOX",
                "name": "genericpoison",
                "moa": "cytotoxin",
                "target": "DNA",
                "clinical_phase": "Launched",
                "indication": "none",
                "inchikey": "EEEEEEEEEEEEEEEEEE-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-PH3::1",
                "broad_id": "BRD-PH3",
                "name": "trialdrug3",
                "moa": "kinase inhibitor",
                "target": "KIT",
                "clinical_phase": "Phase 3",
                "indication": "solid tumor",
                "inchikey": "FFFFFFFFFFFFFFFFFF-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-PH1::1",
                "broad_id": "BRD-PH1",
                "name": "earlydrug1",
                "moa": "kinase inhibitor",
                "target": "SRC",
                "clinical_phase": "Phase 1",
                "indication": "solid tumor",
                "inchikey": "GGGGGGGGGGGGGGGGGG-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-CONST::1",
                "broad_id": "BRD-CONST",
                "name": "constdrug",
                "moa": "inhibitor",
                "target": "NONE",
                "clinical_phase": "Launched",
                "indication": "pain",
                "inchikey": "HHHHHHHHHHHHHHHHHH-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-NAN::1",
                "broad_id": "BRD-NAN",
                "name": "nandrug",
                "moa": "inhibitor",
                "target": "NONE",
                "clinical_phase": "Launched",
                "indication": "pain",
                "inchikey": "IIIIIIIIIIIIIIIIII-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-NOISE::1",
                "broad_id": "BRD-NOISE1",
                "name": "noisedrug1",
                "moa": "inhibitor",
                "target": "Z1",
                "clinical_phase": "Phase 2",
                "indication": "asthma",
                "inchikey": "JJJJJJJJJJJJJJJJJJ-UHFFFAOYSA-N",
            },
            {
                "column_name": "BRD-NOISE::2",
                "broad_id": "BRD-NOISE2",
                "name": "noisedrug2",
                "moa": "inhibitor",
                "target": "Z2",
                "clinical_phase": "Launched",
                "indication": "asthma",
                "inchikey": "KKKKKKKKKKKKKKKKKK-UHFFFAOYSA-N",
            },
        ]
    )
    prism_meta.to_csv(
        raw_dir / "Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv", index=False
    )

    if include_reference:
        pd.DataFrame(
            [
                {
                    "drug_name": "palbociclib",
                    "inchikey": "AHJRHEGDXFFMBM-UHFFFAOYSA-N",
                    "pmda_approved": True,
                    "approved_indications": "HR+/HER2- breast cancer",
                    "is_oncology": True,
                    "is_sarcoma_approved": False,
                    "route": "oral",
                },
                {
                    "drug_name": "doxorubicin",
                    "inchikey": "AOJJSUZBOXZQNB-TZSSRYMLSA-N",
                    "pmda_approved": True,
                    "approved_indications": "soft tissue sarcoma, lymphoma",
                    "is_oncology": True,
                    "is_sarcoma_approved": True,
                    "route": "iv",
                },
            ]
        ).to_csv(ref_dir / "pmda_approved.csv", index=False)

    return {
        "ewing_ids": ewing_ids,
        "osteo_ids": osteo_ids,
        "lipo_ids": lipo_ids,
        "ctrl_ids": ctrl_ids,
    }


@pytest.fixture
def mock_workspace(tmp_path: Path) -> tuple[Path, PipelineConfig, dict[str, Any]]:
    info = create_mock_workspace(tmp_path, zero_hits=False, include_reference=True)
    cfg = build_test_config()
    return tmp_path, cfg, info


@pytest.fixture
def zero_hit_workspace(tmp_path: Path) -> tuple[Path, PipelineConfig, dict[str, Any]]:
    info = create_mock_workspace(tmp_path, zero_hits=True, include_reference=True)
    cfg = build_test_config()
    return tmp_path, cfg, info
