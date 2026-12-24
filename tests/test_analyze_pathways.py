"""Unit tests for Step 4h: Curated pathway enrichment & selenocysteine/GPX4/redox deep-dive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarcoma_drug_discovery.analyze_pathways import run_analyze_pathways
from sarcoma_drug_discovery.config import PipelineConfig


def test_run_analyze_pathways_enrichment_gpx4_redox_and_coupling(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    cfg = PipelineConfig()
    cfg.data.files.omics_expression.filename = "expr.csv"
    cfg.statistics.pathways.min_corr_samples = 10

    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    res_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    res_dir.mkdir(parents=True)

    sarc_ids = [f"S{i}" for i in range(18)]
    ctrl_ids = [f"C{i}" for i in range(30)]
    all_ids = sarc_ids + ctrl_ids

    model_rows = [
        {"ModelID": m, "OncotreeLineage": "Soft Tissue", "OncotreePrimaryDisease": "Ewing Sarcoma", "GrowthPattern": "Adherent", "AgeCategory": "Adult", "Sex": "Male" if i % 2 == 0 else "Female"}
        for i, m in enumerate(sarc_ids)
    ] + [
        {"ModelID": m, "OncotreeLineage": "Lung", "OncotreePrimaryDisease": "NSCLC", "GrowthPattern": "Adherent", "AgeCategory": "Adult", "Sex": "Male" if i % 2 == 0 else "Female"}
        for i, m in enumerate(ctrl_ids)
    ]
    pd.DataFrame(model_rows).to_csv(raw_dir / "Model.csv", index=False)

    # Build CRISPR matrix with strong selenocysteine/GPX4 enrichment in sarcoma
    seleno_genes = [
        ("PSTK", 118672),
        ("SEPSECS", 51091),
        ("SEPHS2", 22928),
        ("EEFSEC", 60678),
        ("SECISBP2", 79048),
        ("TXNRD1", 7296),
        ("GPX4", 2879),  # Common Essential
    ]
    bg_genes = [(f"BG{i}", 10000 + i) for i in range(40)]
    data_c = {}
    for g, eid in seleno_genes + bg_genes:
        data_c[f"{g} ({eid})"] = rng.normal(-0.2, 0.12, size=len(all_ids))
    crispr = pd.DataFrame(data_c, index=all_ids)
    # Create a gradient across sarcoma lines for coupling tests
    grad = np.linspace(-1.4, -0.4, len(sarc_ids))
    for g, eid in seleno_genes:
        col = f"{g} ({eid})"
        crispr.loc[sarc_ids, col] = grad + rng.normal(0.0, 0.05, size=len(sarc_ids))
        if g == "GPX4":
            crispr.loc[ctrl_ids, col] = rng.normal(-0.7, 0.12, size=len(ctrl_ids))
            crispr.loc[sarc_ids, col] = grad - 0.35 + rng.normal(0.0, 0.05, size=len(sarc_ids))
    crispr.to_csv(proc_dir / "crispr_matrix.csv")

    # Expression matrix: ZEB2 high in strongly dependent (more negative) sarcoma lines -> negative rho
    expr = pd.DataFrame(
        {
            "ModelID": all_ids,
            "MKI67 (4288)": rng.normal(5.0, 0.5, size=len(all_ids)),
            "TOP2A (7153)": rng.normal(5.0, 0.5, size=len(all_ids)),
            "ZEB2 (9839)": rng.normal(2.0, 0.5, size=len(all_ids)),
            "SLC7A11 (23657)": rng.normal(3.0, 0.5, size=len(all_ids)),
        }
    )
    expr.loc[expr["ModelID"].isin(sarc_ids), "ZEB2 (9839)"] = np.linspace(6.0, 1.0, len(sarc_ids))
    expr.to_csv(raw_dir / "expr.csv", index=False)

    # PRISM matrix: PITAVASTATIN co-sensitive (negative score when seleno_core is negative -> positive rho)
    prism = pd.DataFrame(
        {
            "CK_PITA": rng.normal(0.0, 0.2, size=len(all_ids)),
            "CK_OTHER": rng.normal(0.0, 0.2, size=len(all_ids)),
        },
        index=all_ids,
    )
    prism.loc[sarc_ids, "CK_PITA"] = np.linspace(-2.0, 0.0, len(sarc_ids)) + rng.normal(0.0, 0.05, size=len(sarc_ids))
    prism.to_csv(proc_dir / "prism_matrix.csv")

    # Mock pan_sarcoma drug_candidates_all CSV
    pd.DataFrame(
        [
            {
                "compound_key": "CK_PITA",
                "drug_name": "PITAVASTATIN",
                "clinical_phase_norm": "Approved",
                "moa": "HMGCR INHIBITOR",
                "mean_diff": -1.0,
                "p_value": 0.001,
                "fdr": 0.04,
                "sec_ic50_sarcoma_median_uM": 1.3,
                "pk_feasibility_tier": "Unmatched",
                "confounder_status": "Robust (Full-Adj FDR)",
            },
            {
                "compound_key": "CK_OTHER",
                "drug_name": "OTHERDRUG",
                "clinical_phase_norm": "Approved",
                "moa": "Other",
                "mean_diff": 0.0,
                "p_value": 0.9,
                "fdr": 0.95,
                "sec_ic50_sarcoma_median_uM": np.nan,
                "pk_feasibility_tier": "Unmatched",
                "confounder_status": "Not Significant (Unadjusted)",
            },
        ]
    ).to_csv(res_dir / "drug_candidates_all_pan_sarcoma.csv", index=False)

    summary = {
        "common_essentials": ["GPX4"],
        "cohorts": {
            "crispr": {
                "control_ids": ctrl_ids,
                "subtypes": {
                    "pan_sarcoma": {"label": "Pan-Sarcoma", "model_ids": sarc_ids, "n_sarcoma": len(sarc_ids)},
                },
            },
            "prism": {
                "control_ids": ctrl_ids,
                "subtypes": {
                    "pan_sarcoma": {"label": "Pan-Sarcoma", "model_ids": sarc_ids, "n_sarcoma": len(sarc_ids)},
                },
            },
        },
    }
    (proc_dir / "preprocess_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    audit = run_analyze_pathways(cfg, tmp_path)
    assert audit["enabled"] is True
    assert audit["gpx4_summary"]["is_common_essential"] is True
    assert audit["gpx4_summary"]["mean_diff"] < -0.3

    enrich = pd.read_csv(res_dir / "pathway_enrichment_crispr.csv")
    sel_row = enrich[enrich["pathway"] == "Selenocysteine Biosynthesis & Translation"].iloc[0]
    assert sel_row["mwu_incl_ce_fdr"] < 0.05
    assert sel_row["mwu_non_ce_fdr"] < 0.05
    assert sel_row["full_adj_p"] < 0.05

    sel_genes = pd.read_csv(res_dir / "pathway_selenocysteine_genes.csv").set_index("gene_symbol")
    assert bool(sel_genes.loc["GPX4", "is_common_essential"]) is True
    assert sel_genes.loc["GPX4", "full_adj_p"] < 0.05

    rdrugs = pd.read_csv(res_dir / "pathway_redox_drugs.csv").set_index("drug_name")
    assert bool(rdrugs.loc["PITAVASTATIN", "in_prism_library"]) is True
    assert rdrugs.loc["PITAVASTATIN", "pan_mean_diff"] == pytest.approx(-1.0)
    assert bool(rdrugs.loc["RSL3", "in_prism_library"]) is False
    assert bool(rdrugs.loc["ML210", "in_prism_library"]) is False

    couplings = pd.read_csv(res_dir / "pathway_seleno_drug_correlations.csv")
    zeb2_c = couplings[(couplings["coupling_type"] == "expression") & (couplings["display_name"] == "ZEB2")].iloc[0]
    assert zeb2_c["spearman_rho"] < -0.8
    assert zeb2_c["interpretation"] == "High expr -> stronger dep"

    pita_c = couplings[(couplings["coupling_type"] == "prism_drug") & (couplings["display_name"] == "PITAVASTATIN")].iloc[0]
    assert pita_c["spearman_rho"] > 0.8
    assert pita_c["interpretation"] == "Co-sensitive (dep -> sensitive)"

    # Stale audit cleanup when disabled
    cfg.statistics.pathways.enabled = False
    assert run_analyze_pathways(cfg, tmp_path) == {}
    assert not (proc_dir / "pathway_audit.json").exists()


def test_classify_confounder_marks_positive_mean_diff_as_not_evaluated() -> None:
    from sarcoma_drug_discovery.analyze_pathways import _classify_confounder

    # Positive mean_diff (less dependent in sarcoma) MUST NOT be labeled Confounded (Growth/Prolif)
    status = _classify_confounder(
        mean_diff=0.19,
        unadj_p=1.5e-7,
        tech_beta=0.16,
        tech_p=1.0e-5,
        full_beta=0.12,
        full_p=1.7e-3,
        full_fdr=0.01,
        fdr_threshold=0.05,
        robust_p_threshold=0.05,
    )
    assert status == "Not Evaluated"
