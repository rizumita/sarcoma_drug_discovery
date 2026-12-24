"""Unit tests for Step 4d DepMap expression validation & biomarker stratification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_biomarkers import (
    analyze_expression_biomarker_drugs,
    analyze_genetic_biomarker_drugs,
    build_genetic_biomarker_status,
    compute_subtype_adjusted_ols,
    enrich_targets_with_expression,
    load_omics_gene_matrix_with_entrez,
    run_analyze_biomarkers,
)
from sarcoma_drug_discovery.config import GeneticBiomarkerSpec
from tests.conftest import build_test_config


def test_enrich_targets_with_expression_flags_unexpressed_and_is_idempotent() -> None:
    cfg = build_test_config()
    cfg.statistics.biomarkers.expr_min_samples_sarcoma = 3
    cfg.statistics.biomarkers.expr_min_samples_control = 4
    sarc_ids = [f"ACH-S{i}" for i in range(1, 7)]
    ctrl_ids = [f"ACH-C{i}" for i in range(1, 11)]

    target_df = pd.DataFrame(
        [
            {"gene_symbol": "FLI1", "is_priority_target": True, "mean_diff": -0.9, "fdr": 1e-4},
            {"gene_symbol": "GHOST", "is_priority_target": True, "mean_diff": -0.6, "fdr": 1e-3},
            {"gene_symbol": "MISSINGG", "is_priority_target": True, "mean_diff": -0.55, "fdr": 2e-3},
            {"gene_symbol": "OTHER", "is_priority_target": False, "mean_diff": -0.1, "fdr": 0.4},
        ]
    )
    expr_df = pd.DataFrame(
        {
            "FLI1": [5.5, 5.2, 6.0, 5.8, 4.9, 5.1] + [0.5] * 10,
            "GHOST": [0.0, 0.2, 0.1, 0.0, 0.3, 0.0] + [0.1] * 10,
            "OTHER": [3.0] * 6 + [3.0] * 10,
        },
        index=sarc_ids + ctrl_ids,
    )

    out1, audit = enrich_targets_with_expression(target_df, expr_df, sarc_ids, ctrl_ids, cfg)
    out2, _ = enrich_targets_with_expression(out1, expr_df, sarc_ids, ctrl_ids, cfg)

    assert list(out1.columns) == list(out2.columns)
    assert out1.equals(out2)

    fli1 = out1[out1["gene_symbol"] == "FLI1"].iloc[0]
    assert bool(fli1["is_expressed_in_sarcoma"]) is True
    assert fli1["expr_validation_status"] == "expressed"
    assert bool(fli1["is_validated_priority_target"]) is True

    ghost = out1[out1["gene_symbol"] == "GHOST"].iloc[0]
    assert bool(ghost["is_expressed_in_sarcoma"]) is False
    assert ghost["expr_validation_status"] == "low_or_unexpressed"
    assert bool(ghost["is_validated_priority_target"]) is False

    miss = out1[out1["gene_symbol"] == "MISSINGG"].iloc[0]
    assert pd.isna(miss["is_expressed_in_sarcoma"])
    assert miss["expr_validation_status"] == "unmeasured"
    assert bool(miss["is_validated_priority_target"]) is False

    assert audit["n_priority_total"] == 3
    assert audit["n_priority_expressed"] == 1
    assert audit["n_priority_low_or_unexpressed"] == 1
    assert audit["n_priority_unmeasured"] == 1
    assert audit["low_or_unexpressed_priority_genes"] == ["GHOST"]


def test_build_genetic_biomarker_status_composite_and_missing_guard() -> None:
    cfg = build_test_config()
    ids = ["M_DAM", "M_HOT", "M_DEL", "M_WT", "M_MISS_CN", "M_AMP"]
    dam = pd.DataFrame({"TP53": [1, 0, 0, 0, 0, 0], "ATRX": [1, 0, 0, 0, 0, 0]}, index=ids)
    hot = pd.DataFrame({"TP53": [0, 1, 0, 0, 0, 0]}, index=ids)
    cn = pd.DataFrame({"TP53": [2.0, 2.0, 0.0, 2.0, np.nan, 2.0], "MDM2": [2.0, 2.0, 2.0, 2.0, np.nan, 8.0]}, index=ids)

    tp53_spec = GeneticBiomarkerSpec(
        name="TP53_altered", gene="TP53", mode="mut_or_del", positive_label="TP53 altered", negative_label="TP53 WT"
    )
    s_tp53 = build_genetic_biomarker_status(tp53_spec, ids, mut_damaging_df=dam, mut_hotspot_df=hot, cn_df=cn, config=cfg)
    assert s_tp53["M_DAM"] is True
    assert s_tp53["M_HOT"] is True
    assert s_tp53["M_DEL"] is True
    assert s_tp53["M_WT"] is False
    assert pd.isna(s_tp53["M_MISS_CN"])  # must NOT misclassify as False

    mdm2_spec = GeneticBiomarkerSpec(
        name="MDM2_amp", gene="MDM2", mode="cn_amp", positive_label="MDM2 amplified", negative_label="MDM2 non-amp"
    )
    s_mdm2 = build_genetic_biomarker_status(mdm2_spec, ids, mut_damaging_df=dam, mut_hotspot_df=hot, cn_df=cn, config=cfg)
    assert s_mdm2["M_AMP"] is True
    assert s_mdm2["M_WT"] is False
    assert pd.isna(s_mdm2["M_MISS_CN"])

    atrx_spec = GeneticBiomarkerSpec(
        name="ATRX_altered", gene="ATRX", mode="mut_only", positive_label="ATRX altered", negative_label="ATRX WT"
    )
    s_atrx = build_genetic_biomarker_status(atrx_spec, ids, mut_damaging_df=dam, mut_hotspot_df=hot, cn_df=None, config=cfg)
    assert s_atrx["M_DAM"] is True
    assert s_atrx["M_WT"] is False


def test_subtype_adjusted_ols_distinguishes_confounding_from_true_effect() -> None:
    rng = np.random.default_rng(7)
    # Completely confounded with subtype -> returns (nan, nan)
    sub_conf = np.array(["Ewing"] * 10 + ["Osteo"] * 10)
    x_conf = np.array([1.0] * 10 + [0.0] * 10)
    y_conf = x_conf * -2.0 + rng.normal(0.0, 0.1, 20)
    b_c, p_c = compute_subtype_adjusted_ols(y_conf, x_conf, sub_conf)
    assert np.isnan(b_c) and np.isnan(p_c)

    # True within-subtype effect
    sub_mix = np.array(["Ewing"] * 10 + ["Osteo"] * 10)
    x_mix = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0] * 2, dtype=float)
    y_mix = np.where(sub_mix == "Ewing", -0.5, 0.5) - 1.5 * x_mix + rng.normal(0.0, 0.1, 20)
    b_m, p_m = compute_subtype_adjusted_ols(y_mix, x_mix, sub_mix)
    assert np.isfinite(b_m) and b_m < -1.0
    assert np.isfinite(p_m) and p_m < 1e-6


def test_genetic_stratification_detects_wt_and_amp_responders() -> None:
    cfg = build_test_config()
    cfg.statistics.biomarkers.min_group_size = 4
    cfg.statistics.biomarkers.genetic_biomarkers = [
        GeneticBiomarkerSpec(
            name="TP53_altered", gene="TP53", mode="mut_or_del", positive_label="TP53 altered", negative_label="TP53 WT"
        ),
        GeneticBiomarkerSpec(
            name="MDM2_amp", gene="MDM2", mode="cn_amp", positive_label="MDM2 amplified", negative_label="MDM2 non-amp"
        ),
    ]
    rng = np.random.default_rng(42)
    ids = [f"M{i:02d}" for i in range(1, 17)]
    tp53_alt = np.array([1] * 8 + [0] * 8)
    mdm2_amp = np.array([0] * 8 + [1] * 4 + [0] * 4)
    subtype_map = {m: ("Ewing" if i % 2 == 0 else "Osteo") for i, m in enumerate(ids)}

    dam = pd.DataFrame({"TP53": tp53_alt}, index=ids)
    cn = pd.DataFrame({"TP53": np.full(16, 2.0), "MDM2": np.where(mdm2_amp == 1, 10.0, 2.0)}, index=ids)

    prism = pd.DataFrame(
        {
            "BRD-NUTLIN": np.where(tp53_alt == 0, -1.8, -0.1) + rng.normal(0.0, 0.08, 16),
            "BRD-MDM2D": np.where(mdm2_amp == 1, -2.0, -0.2) + rng.normal(0.0, 0.08, 16),
            "BRD-NOISE": rng.normal(0.0, 0.2, 16),
        },
        index=ids,
    )
    meta = pd.DataFrame(
        [
            {"compound_key": "BRD-NUTLIN", "drug_name": "idasanutlin", "is_approved": False, "clinical_phase_norm": "Phase 3", "clinical_repurposing_status": "not_approved", "fda_status": "not_approved", "pmda_status": "unchecked", "is_pan_toxic": False, "moa": "MDM2 inhibitor", "target": "MDM2"},
            {"compound_key": "BRD-MDM2D", "drug_name": "mdm2drug", "is_approved": True, "clinical_phase_norm": "Approved", "clinical_repurposing_status": "approved_other_or_unknown", "fda_status": "approved", "pmda_status": "unchecked", "is_pan_toxic": False, "moa": "MDM2 inhibitor", "target": "MDM2"},
            {"compound_key": "BRD-NOISE", "drug_name": "noisedrug", "is_approved": True, "clinical_phase_norm": "Approved", "clinical_repurposing_status": "approved_other_or_unknown", "fda_status": "approved", "pmda_status": "unchecked", "is_pan_toxic": False, "moa": "none", "target": "NONE"},
        ]
    )

    df, audit = analyze_genetic_biomarker_drugs(
        prism, meta, ids, subtype_map, mut_damaging_df=dam, mut_hotspot_df=None, cn_df=cn, config=cfg
    )
    nut = df[(df["biomarker_name"] == "TP53_altered") & (df["drug_name"] == "idasanutlin")].iloc[0]
    assert nut["mean_diff"] > 1.0
    assert nut["responder_arm"] == "TP53 WT"
    assert bool(nut["is_significant_hit"]) is True
    assert nut["subtype_adj_p"] < 1e-4

    mdm = df[(df["biomarker_name"] == "MDM2_amp") & (df["drug_name"] == "mdm2drug")].iloc[0]
    assert mdm["mean_diff"] < -1.0
    assert mdm["responder_arm"] == "MDM2 amplified"
    assert bool(mdm["is_significant_hit"]) is True
    assert audit["TP53_altered"]["tested"] is True
    assert audit["MDM2_amp"]["tested"] is True


def test_expression_correlation_detects_slfn11_parp_sensitivity() -> None:
    cfg = build_test_config()
    cfg.statistics.biomarkers.min_corr_samples = 10
    cfg.statistics.biomarkers.expression_biomarkers = ["SLFN11"]
    rng = np.random.default_rng(123)
    ids = [f"M{i:02d}" for i in range(1, 21)]
    slfn11 = np.linspace(0.0, 6.0, 20)
    subtype_map = {m: ("Ewing" if i % 2 == 0 else "Osteo") for i, m in enumerate(ids)}

    expr = pd.DataFrame({"SLFN11": slfn11}, index=ids)
    prism = pd.DataFrame(
        {
            "BRD-TALA": -0.45 * slfn11 + rng.normal(0.0, 0.1, 20),
            "BRD-NOISE": rng.normal(0.0, 0.3, 20),
        },
        index=ids,
    )
    meta = pd.DataFrame(
        [
            {"compound_key": "BRD-TALA", "drug_name": "TALAZOPARIB", "is_approved": True, "clinical_phase_norm": "Approved", "clinical_repurposing_status": "jp_approved_offlabel", "fda_status": "approved", "pmda_status": "approved", "is_pan_toxic": False, "moa": "PARP inhibitor", "target": "PARP1"},
            {"compound_key": "BRD-NOISE", "drug_name": "NOISEDRUG", "is_approved": True, "clinical_phase_norm": "Approved", "clinical_repurposing_status": "approved_other_or_unknown", "fda_status": "approved", "pmda_status": "unchecked", "is_pan_toxic": False, "moa": "none", "target": "NONE"},
        ]
    )

    df, audit = analyze_expression_biomarker_drugs(expr, prism, meta, ids, subtype_map, cfg)
    tala = df[df["drug_name"] == "TALAZOPARIB"].iloc[0]
    assert tala["spearman_rho"] < -0.9
    assert tala["sensitivity_direction"] == "high_expr_sensitive"
    assert bool(tala["is_significant_hit"]) is True
    assert tala["subtype_adj_p"] < 1e-6
    assert audit["SLFN11"]["n_significant_hits"] == 1


def test_run_analyze_biomarkers_skips_safely_when_unconfigured(tmp_path: Path) -> None:
    cfg = build_test_config()
    out = run_analyze_biomarkers(cfg, tmp_path)
    assert out == {}
    assert not (tmp_path / "data" / "processed" / "biomarker_audit.json").exists()


def test_expression_validation_entrez_id_fallback(tmp_path: Path) -> None:
    cfg = build_test_config()
    cfg.statistics.biomarkers.expr_min_samples_sarcoma = 3
    cfg.statistics.biomarkers.expr_min_samples_control = 4
    sarc_ids = [f"ACH-S{i}" for i in range(1, 6)]
    ctrl_ids = [f"ACH-C{i}" for i in range(1, 9)]

    expr_path = tmp_path / "expr.csv"
    expr_raw = pd.DataFrame(
        {"EEF1AKNMT (51603)": [4.5] * 5 + [2.0] * 8},
        index=sarc_ids + ctrl_ids,
    )
    expr_raw.index.name = ""
    expr_raw.to_csv(expr_path)

    expr_df, entrez_map = load_omics_gene_matrix_with_entrez(expr_path)
    assert entrez_map["51603"] == "EEF1AKNMT"

    target_df = pd.DataFrame(
        [
            {"gene_symbol": "METTL13", "entrez_id": 51603.0, "is_priority_target": True, "mean_diff": -0.3, "fdr": 1e-4},
            {"gene_symbol": "TRULY_MISSING", "entrez_id": 999999, "is_priority_target": False, "mean_diff": -0.1, "fdr": 0.5},
        ]
    )
    out, audit = enrich_targets_with_expression(
        target_df, expr_df, sarc_ids, ctrl_ids, cfg, entrez_to_symbol=entrez_map
    )
    m13 = out[out["gene_symbol"] == "METTL13"].iloc[0]
    assert m13["expr_validation_status"] == "expressed"
    assert bool(m13["is_validated_priority_target"]) is True
    assert abs(float(m13["expr_sarcoma_median_log2tpm"]) - 4.5) < 1e-6

    miss = out[out["gene_symbol"] == "TRULY_MISSING"].iloc[0]
    assert miss["expr_validation_status"] == "unmeasured"
    assert audit["n_matched_by_entrez_fallback"] == 1


def test_inactive_noise_drugs_rejected_by_activity_gate() -> None:
    cfg = build_test_config()
    cfg.statistics.biomarkers.min_group_size = 4
    cfg.statistics.biomarkers.min_corr_samples = 10
    cfg.statistics.biomarkers.responder_mean_max = -0.5
    cfg.statistics.biomarkers.corr_high_low_diff_abs_min = 0.5
    cfg.statistics.biomarkers.genetic_biomarkers = [
        GeneticBiomarkerSpec(
            name="RB1_loss", gene="RB1", mode="mut_or_del", positive_label="RB1 loss", negative_label="RB1 intact"
        )
    ]
    cfg.statistics.biomarkers.expression_biomarkers = ["SLFN11"]

    rng = np.random.default_rng(77)
    ids = [f"M{i:02d}" for i in range(1, 21)]
    rb1_alt = np.array([1] * 6 + [0] * 14)
    slfn11 = np.linspace(0.0, 6.0, 20)
    subtype_map = {m: ("Ewing" if i % 2 == 0 else "Osteo") for i, m in enumerate(ids)}

    dam = pd.DataFrame({"RB1": rb1_alt}, index=ids)
    expr = pd.DataFrame({"SLFN11": slfn11}, index=ids)
    prism = pd.DataFrame(
        {
            # Inactive noise: mean_diff = +0.6 but responder_mean = 0.0 > -0.5
            "BRD-NOISE-GEN": np.where(rb1_alt == 1, 0.6, 0.0) + rng.normal(0.0, 0.05, 20),
            # Active biological hit: responder_mean = -1.2 <= -0.5
            "BRD-TRILA": np.where(rb1_alt == 1, -0.1, -1.2) + rng.normal(0.0, 0.05, 20),
            # Inactive noise expression correlation: hi=+0.2, lo=-0.1 (responder_mean=-0.1 > -0.5)
            "BRD-NOISE-EXP": 0.08 * slfn11 - 0.15 + rng.normal(0.0, 0.03, 20),
            # Active SLFN11 drug: hi=-1.8, lo=-0.2
            "BRD-VOREL": -0.45 * slfn11 + 0.3 + rng.normal(0.0, 0.05, 20),
        },
        index=ids,
    )
    meta = pd.DataFrame(
        [
            {"compound_key": k, "drug_name": n, "is_approved": False, "clinical_phase_norm": "Phase 2", "clinical_repurposing_status": "not_approved", "fda_status": "not_approved", "pmda_status": "unchecked", "is_pan_toxic": False, "moa": "test", "target": "T"}
            for k, n in [
                ("BRD-NOISE-GEN", "ROSIPTOR_LIKE"),
                ("BRD-TRILA", "TRILACICLIB_LIKE"),
                ("BRD-NOISE-EXP", "PROCYSTEINE_LIKE"),
                ("BRD-VOREL", "VORELOXIN_LIKE"),
            ]
        ]
    )

    g_df, _ = analyze_genetic_biomarker_drugs(
        prism, meta, ids, subtype_map, mut_damaging_df=dam, mut_hotspot_df=None, cn_df=None, config=cfg
    )
    gn = g_df[g_df["drug_name"] == "ROSIPTOR_LIKE"].iloc[0]
    assert bool(gn["is_significant_hit"]) is False
    assert bool(gn["is_exploratory_hit"]) is False
    gt = g_df[g_df["drug_name"] == "TRILACICLIB_LIKE"].iloc[0]
    assert bool(gt["is_significant_hit"]) is True
    assert gt["responder_mean"] < -0.5

    e_df, _ = analyze_expression_biomarker_drugs(expr, prism, meta, ids, subtype_map, cfg)
    en = e_df[e_df["drug_name"] == "PROCYSTEINE_LIKE"].iloc[0]
    assert bool(en["is_significant_hit"]) is False
    assert bool(en["is_exploratory_hit"]) is False
    ev = e_df[e_df["drug_name"] == "VORELOXIN_LIKE"].iloc[0]
    assert bool(ev["is_significant_hit"]) is True
    assert ev["responder_mean"] < -0.5
