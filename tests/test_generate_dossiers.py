"""Unit tests for Step 4i: 1-page visual & Markdown clinical drug dossier generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.generate_dossiers import (
    evaluate_prism_4pl,
    run_generate_dossiers,
    select_dossier_candidates,
)


def test_evaluate_prism_4pl_matches_ic50_and_handles_invalid() -> None:
    doses = np.array([0.001, 0.01, 0.1, 0.5, 1.0, 10.0])
    y = evaluate_prism_4pl(doses, upper_limit=1.0, lower_limit=0.0, ec50=0.5, slope=2.0)
    assert y[0] > 0.99
    assert y[3] == pytest.approx(0.5, abs=1e-6)
    assert y[-1] < 0.01
    # Monotonically decreasing for positive slope
    assert np.all(np.diff(y) < 0)

    bad = evaluate_prism_4pl(doses, upper_limit=1.0, lower_limit=0.0, ec50=0.0, slope=1.5)
    assert np.all(np.isnan(bad))


def test_select_dossier_candidates_multitrack_dedup_and_pk_filter(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True)
    cfg = PipelineConfig()

    pd.DataFrame(
        [
            {"drug_name": "METHOTREXATE", "pk_feasibility_tier": "Reachable (>=1x)", "pk_unbound_cmax_to_ic50_ratio": 56.5},
            {"drug_name": "NIFUROXAZIDE", "pk_feasibility_tier": "Unlikely (Non-systemic/GI)", "pk_unbound_cmax_to_ic50_ratio": np.nan},
            {"drug_name": "OLAPARIB", "pk_feasibility_tier": "Inactive in Secondary (>10 uM)", "pk_unbound_cmax_to_ic50_ratio": 0.2},
            {"drug_name": "NIRAPARIB", "pk_feasibility_tier": "Borderline (0.25-1x)", "pk_unbound_cmax_to_ic50_ratio": 0.5},
        ]
    ).to_csv(res_dir / "drug_candidates_approved_pan_sarcoma.csv", index=False)

    pd.DataFrame(
        [
            {"drug_name": "niraparib", "sec_fdr_validated": True, "pk_feasibility_tier": "Reachable (>=1x)", "pk_unbound_cmax_to_ic50_ratio": 1.45},
            {"drug_name": "topotecan", "sec_fdr_validated": True, "pk_feasibility_tier": "Reachable (>=1x)", "pk_unbound_cmax_to_ic50_ratio": 1.09},
        ]
    ).to_csv(res_dir / "drug_secondary_summary_ewing_sarcoma.csv", index=False)

    pd.DataFrame(
        [
            {"biomarker_name": "RB1_loss", "drug_name": "TRILACICLIB", "is_significant_hit": True, "is_pan_toxic": False, "pk_feasibility_tier": "IC50 Unmeasured", "pk_unbound_cmax_to_ic50_ratio": np.nan},
        ]
    ).to_csv(res_dir / "biomarker_genetic_drug_stratification.csv", index=False)

    pd.DataFrame(
        [
            {"biomarker_gene": "SLFN11", "drug_name": "VORELOXIN", "is_significant_hit": True, "is_pan_toxic": False, "pk_feasibility_tier": "Borderline (0.25-1x)", "pk_unbound_cmax_to_ic50_ratio": 0.95},
            {"biomarker_gene": "SLFN11", "drug_name": "CICLOPIROX", "is_significant_hit": True, "is_pan_toxic": False, "pk_feasibility_tier": "Unlikely (<0.25x)", "pk_unbound_cmax_to_ic50_ratio": 0.02},
        ]
    ).to_csv(res_dir / "biomarker_expression_drug_correlations.csv", index=False)

    cands = select_dossier_candidates(res_dir, cfg)
    names = [c["drug_name"].upper() for c in cands]
    assert names == ["METHOTREXATE", "NIRAPARIB", "TOPOTECAN", "VORELOXIN", "TRILACICLIB"]
    nira = next(c for c in cands if c["drug_name"].upper() == "NIRAPARIB")
    assert nira["focus_subtype"] == "ewing_sarcoma"
    assert "Secondary FDR (ewing_sarcoma)" in nira["selection_reasons"]
    assert "Primary Approved (pan_sarcoma)" in nira["selection_reasons"]


def test_run_generate_dossiers_curves_fallback_and_stale_cleanup(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    cfg = PipelineConfig()
    cfg.data.files.prism_secondary.filename = "secondary.csv"
    cfg.data.files.omics_expression.filename = "expr.csv"
    cfg.data.files.omics_mutations_damaging.filename = "mut.csv"

    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    res_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    res_dir.mkdir(parents=True)

    ew_ids = [f"EW{i}" for i in range(6)]
    os_ids = [f"OS{i}" for i in range(6)]
    ctrl_ids = [f"C{i}" for i in range(15)]
    sarc_ids = ew_ids + os_ids
    all_ids = sarc_ids + ctrl_ids

    pd.DataFrame(
        [
            {"ModelID": m, "OncotreePrimaryDisease": "Ewing Sarcoma"} for m in ew_ids
        ] + [
            {"ModelID": m, "OncotreePrimaryDisease": "Osteosarcoma"} for m in os_ids
        ] + [
            {"ModelID": m, "OncotreePrimaryDisease": "NSCLC"} for m in ctrl_ids
        ]
    ).to_csv(raw_dir / "Model.csv", index=False)

    prism = pd.DataFrame(
        {
            "CK_MTX": rng.normal(0.0, 0.25, size=len(all_ids)),
            "CK_TRILA": rng.normal(0.0, 0.25, size=len(all_ids)),
        },
        index=all_ids,
    )
    prism.loc[ew_ids, "CK_MTX"] = -1.4
    prism.loc[ew_ids, "CK_TRILA"] = -1.2
    prism.to_csv(proc_dir / "prism_matrix.csv")

    pd.DataFrame(
        {
            "ModelID": sarc_ids,
            "SLFN11 (91607)": np.linspace(6.0, 1.0, len(sarc_ids)),
        }
    ).to_csv(raw_dir / "expr.csv", index=False)

    # RB1 loss in Osteosarcoma, intact in Ewing
    pd.DataFrame(
        {
            "ModelID": sarc_ids,
            "RB1 (5925)": [0] * len(ew_ids) + [1] * len(os_ids),
        }
    ).to_csv(raw_dir / "mut.csv", index=False)

    sec_rows = []
    for m in ew_ids:
        sec_rows.append({"depmap_id": m, "screen_id": "HTS002", "name": "methotrexate", "upper_limit": 1.0, "lower_limit": 0.05, "slope": 2.0, "ec50": 0.02, "ic50": 0.02, "auc": 0.35, "r2": 0.85, "passed_str_profiling": True})
    # Inverted slope curve for an extra control row must not crash or skew Control median
    sec_rows.append({"depmap_id": ctrl_ids[0], "screen_id": "HTS002", "name": "methotrexate", "upper_limit": 1.0, "lower_limit": 0.45, "slope": -5.0, "ec50": 0.002, "ic50": 0.001, "auc": 0.80, "r2": 0.75, "passed_str_profiling": True})
    for m in ctrl_ids[1:6]:
        sec_rows.append({"depmap_id": m, "screen_id": "HTS002", "name": "methotrexate", "upper_limit": 1.0, "lower_limit": 0.4, "slope": 1.2, "ec50": 2.0, "ic50": 2.5, "auc": 0.85, "r2": 0.65, "passed_str_profiling": True})
    pd.DataFrame(sec_rows).to_csv(raw_dir / "secondary.csv", index=False)

    for slug in ("pan_sarcoma", "ewing_sarcoma"):
        pd.DataFrame(
            [
                {
                    "compound_key": "CK_MTX",
                    "drug_name": "METHOTREXATE",
                    "clinical_phase_norm": "Approved",
                    "clinical_repurposing_status": "jp_approved_offlabel",
                    "fda_status": "approved",
                    "pmda_status": "approved",
                    "moa": "DHFR INHIBITOR",
                    "target": "DHFR",
                    "mean_diff": -1.2,
                    "fdr": 0.005,
                    "is_pan_toxic": False,
                    "sec_n_sarcoma": 6,
                    "sec_auc_diff": -0.45,
                    "sec_auc_fdr": 0.01,
                    "sec_ic50_sarcoma_median_uM": 0.02,
                    "sec_ic50_control_median_uM": 2.5,
                    "sec_sarcoma_median_r2": 0.85,
                    "sec_validated": True,
                    "pk_dose_regimen": "20 mg/m2",
                    "pk_route": "IV",
                    "pk_total_cmax_uM": 1.3,
                    "pk_ppb_raw": "50%",
                    "pk_is_fu_upper_bound": False,
                    "pk_unbound_cmax_uM": 0.65,
                    "pk_unbound_cmax_to_ic50_ratio": 32.5,
                    "pk_ic50_bound_type": "exact",
                    "pk_feasibility_tier": "Reachable (>=1x)",
                    "pk_notes": "",
                    "tech_adj_beta": -1.0,
                    "tech_adj_p": 0.002,
                    "full_adj_beta": -0.95,
                    "full_adj_p": 0.003,
                    "full_adj_fdr": 0.02,
                    "adherent_mean_diff": -1.1,
                    "confounder_status": "Robust (Full-Adj FDR)",
                },
                {
                    "compound_key": "CK_TRILA",
                    "drug_name": "TRILACICLIB",
                    "clinical_phase_norm": "Phase 2",
                    "clinical_repurposing_status": "not_approved",
                    "fda_status": "unchecked",
                    "pmda_status": "not_approved",
                    "moa": "CDK4/6 INHIBITOR",
                    "target": "CDK4, CDK6",
                    "mean_diff": -0.5,
                    "fdr": 0.3,
                    "is_pan_toxic": False,
                    "sec_n_sarcoma": np.nan,
                    "pk_feasibility_tier": "IC50 Unmeasured",
                    "confounder_status": "Not Significant (Unadjusted)",
                },
            ]
        ).to_csv(res_dir / f"drug_candidates_all_{slug}.csv", index=False)

    pd.DataFrame(
        [
            {"drug_name": "METHOTREXATE", "pk_feasibility_tier": "Reachable (>=1x)", "pk_unbound_cmax_to_ic50_ratio": 32.5},
        ]
    ).to_csv(res_dir / "drug_candidates_approved_ewing_sarcoma.csv", index=False)

    pd.DataFrame(
        [
            {
                "biomarker_name": "RB1_loss",
                "drug_name": "TRILACICLIB",
                "is_significant_hit": True,
                "is_pan_toxic": False,
                "pk_feasibility_tier": "IC50 Unmeasured",
                "mean_diff": 1.0,
                "fdr": 0.001,
                "subtype_adj_p": 0.005,
            }
        ]
    ).to_csv(res_dir / "biomarker_genetic_drug_stratification.csv", index=False)

    summary = {
        "cohorts": {
            "prism": {
                "control_ids": ctrl_ids,
                "subtypes": {
                    "pan_sarcoma": {"label": "Pan", "model_ids": sarc_ids, "n_sarcoma": len(sarc_ids)},
                    "ewing_sarcoma": {"label": "Ewing", "model_ids": ew_ids, "n_sarcoma": len(ew_ids)},
                    "osteosarcoma": {"label": "Osteo", "model_ids": os_ids, "n_sarcoma": len(os_ids)},
                },
            }
        }
    }
    (proc_dir / "preprocess_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # Plant stale dossier files and confirm cleanup removes them
    stale_dir = res_dir / "dossiers"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "dossier_old_drug.md").write_text("stale", encoding="utf-8")
    (stale_dir / "dossier_old_drug.png").write_bytes(b"stale")

    audit = run_generate_dossiers(cfg, tmp_path)
    assert audit["n_dossiers"] == 2
    assert (res_dir / "dossiers" / "dossier_methotrexate.png").exists()
    assert (res_dir / "dossiers" / "dossier_methotrexate.md").exists()
    assert (res_dir / "dossiers" / "dossier_trilaciclib.png").exists()
    assert (res_dir / "dossiers" / "dossier_trilaciclib.md").exists()
    assert not (stale_dir / "dossier_old_drug.md").exists()
    assert not (stale_dir / "dossier_old_drug.png").exists()
    assert (res_dir / "dossiers" / "index.md").exists()
    assert (proc_dir / "dossier_audit.json").exists()

    # Verify proliferation-gene overlap caveat helper
    from sarcoma_drug_discovery.generate_dossiers import _build_caveats_list
    cav = _build_caveats_list({"norm_name": "voreloxin", "target": "TOP2A", "pk_notes": "", "pk_feasibility_tier": "Borderline (0.25-1x)", "sec_ic50_sarcoma_median_uM": 0.53}, cfg)
    assert any("TOP2A" in c and "over-adjust" in c for c in cav)

    # Stale cleanup when disabled
    cfg.dossiers.enabled = False
    assert run_generate_dossiers(cfg, tmp_path) == {}
    assert not (proc_dir / "dossier_audit.json").exists()
