"""Unit tests for Track A: genetic synthetic lethality and drug resistance combinations."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from sarcoma_drug_discovery.analyze_synthetic_lethality import (
    RESISTANCE_EXPRESSION_MARKERS,
    _build_subtype_design,
    _compute_max_leverage,
    _fisher_ci95_vec,
    _vectorized_spearman_group,
    run_analyze_synthetic_lethality,
)
from sarcoma_drug_discovery.config import PipelineConfig


def _write_mock_tcga_tarball(path: Path, gene_values: dict[str, list[float]]) -> None:
    sample_ids = [f"TCGA-XX-{i:04d}-01" for i in range(len(next(iter(gene_values.values()))))]
    rows = []
    for gene, vals in gene_values.items():
        row = {"Hugo_Symbol": gene, "Entrez_Gene_Id": 1}
        for sid, v in zip(sample_ids, vals):
            row[sid] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    tsv_bytes = df.to_csv(sep="\t", index=False).encode("utf-8")

    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo("sarc_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt")
        info.size = len(tsv_bytes)
        tf.addfile(info, io.BytesIO(tsv_bytes))


def _build_synthetic_workspace(
    tmp_path: Path,
    *,
    fdr_threshold: float = 0.05,
    top_hits_per_pair: int = 2,
    include_qc_contaminant: bool = True,
) -> tuple[PipelineConfig, list[str]]:
    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    n_sarc = 24
    sarc_ids = [f"ACH-S{i:03d}" for i in range(n_sarc)]
    if include_qc_contaminant:
        sarc_ids[9] = "ACH-001275"
    ctrl_ids = [f"ACH-C{i:03d}" for i in range(20)]

    # Include a singleton subtype to verify singleton dropping in HC3 OLS.
    subtypes = (
        ["Liposarcoma"] * 8
        + ["Osteosarcoma"] * 8
        + ["Ewing Sarcoma"] * 7
        + ["SingletonSubtype"]
    )
    model_rows = []
    for idx, (mid, sub) in enumerate(zip(sarc_ids, subtypes)):
        model_rows.append(
            {
                "ModelID": mid,
                "PatientID": f"PT-{mid}",
                "OncotreeLineage": "Soft Tissue",
                "OncotreePrimaryDisease": sub,
                "OncotreeSubtype": sub,
                "StrippedCellLineName": f"CELL_{mid}",
                "RRID": f"CVCL_{mid}",
                "GrowthPattern": "Adherent",
                "AgeCategory": "Adult",
                "Sex": "Male" if idx % 2 == 0 else "Female",
            }
        )
    for mid in ctrl_ids:
        model_rows.append(
            {
                "ModelID": mid,
                "PatientID": f"PT-{mid}",
                "OncotreeLineage": "Lung",
                "OncotreePrimaryDisease": "NSCLC",
                "OncotreeSubtype": "NSCLC",
                "StrippedCellLineName": f"CTRL_{mid}",
                "RRID": f"CVCL_{mid}",
                "GrowthPattern": "Adherent",
                "AgeCategory": "Adult",
                "Sex": "Female",
            }
        )
    pd.DataFrame(model_rows).to_csv(raw_dir / "Model.csv", index=False)

    # Genetic alterations:
    # - MDM2_amp in first 6 lines (small sample < 8 -> triggers small_sample_hc3_warning!)
    # - CDK4_amp in lines 0..3 and 6 (shares 4/7 with MDM2_amp -> Jaccard 4/7)
    # - RB1_loss in lines 8..13 (includes ACH-001275 at idx 9)
    # - TP53_altered in even lines
    # - ATRX_altered in 1 line only (skipped: n_alt=1 < min_group_size=4)
    mdm2_amp_mask = np.array([i < 6 for i in range(n_sarc)])
    cdk4_amp_mask = np.array([i in {0, 1, 2, 3, 6} for i in range(n_sarc)])
    rb1_loss_mask = np.array([8 <= i < 14 for i in range(n_sarc)])
    tp53_alt_mask = np.array([i % 2 == 0 for i in range(n_sarc)])
    cdkn2a_loss_mask = np.array([14 <= i < 19 for i in range(n_sarc)])
    myc_amp_mask = np.array([16 <= i < 21 for i in range(n_sarc)])
    atrx_alt_mask = np.array([i == 0 for i in range(n_sarc)])

    cn_df = pd.DataFrame(
        {
            "ModelID": sarc_ids,
            "MDM2 (4193)": np.where(mdm2_amp_mask, 10.0, 2.0),
            "CDK4 (1019)": np.where(cdk4_amp_mask, 10.0, 2.0),
            "MYC (4609)": np.where(myc_amp_mask, 10.0, 2.0),
            "TP53 (7157)": np.full(n_sarc, 2.0),
            "RB1 (5925)": np.where(rb1_loss_mask, 0.0, 2.0),
            "CDKN2A (1029)": np.where(cdkn2a_loss_mask, 0.0, 2.0),
        }
    )
    cn_df.to_csv(raw_dir / "OmicsAbsoluteCNGene.csv", index=False)

    dam_df = pd.DataFrame(
        {
            "ModelID": sarc_ids,
            "TP53 (7157)": np.where(tp53_alt_mask, 1.0, 0.0),
            "RB1 (5925)": np.where(rb1_loss_mask, 1.0, 0.0),
            "CDKN2A (1029)": np.zeros(n_sarc),
            "ATRX (546)": np.where(atrx_alt_mask, 1.0, 0.0),
        }
    )
    dam_df.to_csv(raw_dir / "OmicsSomaticMutationsMatrixDamaging.csv", index=False)
    dam_df.to_csv(raw_dir / "OmicsSomaticMutationsMatrixHotspot.csv", index=False)

    # CRISPR matrix with strong positive controls, MANY subtype-adjusted sig hits,
    # and strong collateral-sensitivity genes to force top_hits_per_pair truncation check.
    adj_sig_genes = [f"ADJHIT{i}" for i in range(6)]
    genes = [
        "MDM2",
        "CDK4",
        "CDK6",
        "SLSYN",
        "ESSGENE",
        "TXNRD1",
        "PSTK",
        "GPX4",
        "PARP1",
        "TOP1",
    ] + adj_sig_genes + [f"BG{i}" for i in range(34)]
    crispr_vals = rng.normal(-0.1, 0.25, size=(n_sarc, len(genes)))
    g_idx = {g: i for i, g in enumerate(genes)}

    # Positive controls: MDM2_amp -> MDM2 & CDK4 sensitive (<0)
    crispr_vals[mdm2_amp_mask, g_idx["MDM2"]] -= 1.4
    crispr_vals[mdm2_amp_mask, g_idx["CDK4"]] -= 1.1
    # Positive controls: RB1_loss -> CDK4 & CDK6 resistant (>0)
    crispr_vals[rb1_loss_mask, g_idx["CDK4"]] += 0.9
    crispr_vals[rb1_loss_mask, g_idx["CDK6"]] += 0.85
    # Synthetic lethal non-CE gene for TP53_altered
    crispr_vals[tp53_alt_mask, g_idx["SLSYN"]] -= 1.2
    # Common essential
    crispr_vals[:, g_idx["ESSGENE"]] -= 1.8

    # Inject 6 MDM2_amp subtype-adjusted significant hits (large subtype offset masks unadj Welch,
    # or strong signal across all 6 so top_hits_per_pair=2 alone would drop some of them!)
    sub_arr = np.array(subtypes)
    for k, g in enumerate(adj_sig_genes):
        offset = np.where(sub_arr == "Liposarcoma", 0.55, 0.0)
        crispr_vals[:, g_idx[g]] = (
            offset
            - (0.9 + 0.02 * k) * mdm2_amp_mask.astype(float)
            + rng.normal(0.0, 0.02, size=n_sarc)
        )

    # PRISM DOXORUBICIN resistance metric (higher = more resistant)
    dox_lfc = rng.normal(-0.5, 0.8, size=n_sarc)
    crispr_vals[:, g_idx["TXNRD1"]] = -0.5 - 0.65 * dox_lfc + rng.normal(0.0, 0.12, size=n_sarc)
    # Also inject 4 non-spotlight subtype-adjusted resistance hits (top_hits_per_pair=2!)
    for k in range(4):
        bg = f"BG{k}"
        offset = np.where(sub_arr == "Osteosarcoma", 0.8, 0.0)
        crispr_vals[:, g_idx[bg]] = (
            offset - (0.5 + 0.01 * k) * dox_lfc + rng.normal(0.0, 0.02, size=n_sarc)
        )

    crispr_df = pd.DataFrame(
        crispr_vals,
        index=sarc_ids,
        columns=[f"{g} ({100 + i})" for i, g in enumerate(genes)],
    )
    crispr_df.index.name = "ModelID"
    crispr_df.to_csv(proc_dir / "crispr_matrix.csv")

    expr_genes = sorted(
        set(RESISTANCE_EXPRESSION_MARKERS) | {"MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1"}
    )
    expr_vals = rng.normal(3.0, 0.8, size=(n_sarc, len(expr_genes)))
    e_idx = {g: i for i, g in enumerate(expr_genes)}
    expr_vals[:, e_idx["ABCB1"]] = 2.5 + 1.4 * dox_lfc + rng.normal(0.0, 0.25, size=n_sarc)
    expr_vals[:, e_idx["SLFN11"]] = 4.0 - 1.2 * dox_lfc + rng.normal(0.0, 0.25, size=n_sarc)

    expr_df = pd.DataFrame(
        expr_vals,
        index=sarc_ids,
        columns=[f"{g} ({500 + i})" for i, g in enumerate(expr_genes)],
    )
    expr_df.index.name = "ModelID"
    expr_df.to_csv(raw_dir / "OmicsExpressionProteinCodingGenesTPMLogp1.csv")

    prism_mat = pd.DataFrame(
        {
            "BRD-DOX": dox_lfc,
            "BRD-TAL": rng.normal(-0.2, 0.6, size=n_sarc),
        },
        index=sarc_ids,
    )
    prism_mat.index.name = "ModelID"
    prism_mat.to_csv(proc_dir / "prism_matrix.csv")
    pd.DataFrame(
        [
            {"compound_key": "BRD-DOX", "broad_id": "BRD-DOX", "drug_name": "DOXORUBICIN"},
            {"compound_key": "BRD-TAL", "broad_id": "BRD-TAL", "drug_name": "TALAZOPARIB"},
        ]
    ).to_csv(proc_dir / "prism_meta.csv", index=False)

    ctrp_rows = [
        {
            "cell_line_name": f"CELL_{mid}",
            "rrid": f"CVCL_{mid}",
            "drug_name": "1S,3R-RSL-3",
            "auc": 0.4 + 0.02 * i,
        }
        for i, mid in enumerate(sarc_ids)
    ]
    pd.DataFrame(ctrp_rows).to_csv(raw_dir / "CTRPv2.csv", index=False)

    gdsc_rows = [
        {
            "CELL_LINE_NAME": f"CELL_{mid}",
            "DRUG_NAME": "Olaparib",
            "AUC": 0.5 + 0.015 * i,
            "LN_IC50": -0.5 + 0.05 * i,
        }
        for i, mid in enumerate(sarc_ids)
    ]
    pd.DataFrame(gdsc_rows).to_csv(raw_dir / "GDSC2.csv", index=False)

    _write_mock_tcga_tarball(
        raw_dir / "sarc_tcga_pan_can_atlas_2018.tar.gz",
        {"GPX4": [15.0, 31.0, 63.0], "TXNRD1": [7.0, 15.0, 31.0]},
    )

    summary = {
        "common_essentials": ["ESSGENE"],
        "cohorts": {
            "crispr": {
                "subtypes": {"pan_sarcoma": {"model_ids": sarc_ids}},
                "control_ids": ctrl_ids,
            },
            "prism": {
                "subtypes": {"pan_sarcoma": {"model_ids": sarc_ids}},
                "control_ids": ctrl_ids,
            },
        },
    }
    (proc_dir / "preprocess_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    cfg = PipelineConfig.model_validate(
        {
            "data": {
                "files": {
                    "model": {"filename": "Model.csv"},
                    "omics_expression": {"filename": "OmicsExpressionProteinCodingGenesTPMLogp1.csv"},
                    "omics_mutations_damaging": {"filename": "OmicsSomaticMutationsMatrixDamaging.csv"},
                    "omics_mutations_hotspot": {"filename": "OmicsSomaticMutationsMatrixHotspot.csv"},
                    "omics_cn": {"filename": "OmicsAbsoluteCNGene.csv"},
                    "ctrp_v2": {"filename": "CTRPv2.csv"},
                    "gdsc2": {"filename": "GDSC2.csv"},
                    "tcga_sarc_tarball": {"filename": "sarc_tcga_pan_can_atlas_2018.tar.gz"},
                }
            },
            "statistics": {
                "fdr_threshold": fdr_threshold,
                "biomarkers": {"min_group_size": 4, "min_corr_samples": 10},
                "sl_resistance": {"top_hits_per_pair": top_hits_per_pair},
            },
        }
    )
    return cfg, sarc_ids


def test_build_subtype_design_drops_singletons() -> None:
    subtypes = np.array(["A", "A", "A", "B", "B", "Singleton1", "Singleton2"], dtype=object)
    prolif = np.array([0.1, 0.2, 0.3, -0.2, 0.0, 0.5, -0.5])
    keep, Z, n_kept, n_drop = _build_subtype_design(subtypes, prolif=prolif)
    assert n_kept == 2
    assert n_drop == 2
    assert keep.tolist() == [True, True, True, True, True, False, False]
    assert Z.shape == (5, 3)


def test_compute_max_leverage_matches_hat_matrix() -> None:
    x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    Z = np.column_stack([np.ones(8), np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=float)])
    X = np.column_stack([x, Z])
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    expected = float(np.max(np.diag(H)))
    got = _compute_max_leverage(x, Z)
    assert np.isclose(got, expected, atol=1e-12)
    assert got > 0.8  # triggers high-leverage warning


def test_fisher_ci95_and_spearman_match_scipy_with_zero_inf() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=18)
    x[0] = x[1]
    Y = rng.normal(size=(18, 4))
    Y[:, 0] = x * 2.0
    Y[:, 1] = -x * 3.0
    Y[:, 2] = 5.0

    rho, p = _vectorized_spearman_group(x, Y)
    lo, hi = _fisher_ci95_vec(rho, np.full(4, 18))

    assert np.isclose(rho[0], 1.0)
    assert np.isclose(lo[0], 1.0) and np.isclose(hi[0], 1.0)
    assert np.isclose(rho[1], -1.0)
    assert np.isclose(lo[1], -1.0) and np.isclose(hi[1], -1.0)
    assert np.isnan(rho[2]) and np.isnan(p[2])

    ref = stats.spearmanr(x, Y[:, 3])
    assert np.isclose(rho[3], ref.statistic, atol=1e-12)
    assert np.isclose(p[3], ref.pvalue, atol=1e-12)
    assert np.all(np.isfinite(lo[np.isfinite(rho)]))
    assert np.all(np.isfinite(hi[np.isfinite(rho)]))


def test_run_analyze_synthetic_lethality_end_to_end(tmp_path: Path) -> None:
    cfg, sarc_ids = _build_synthetic_workspace(
        tmp_path, fdr_threshold=0.05, top_hits_per_pair=2, include_qc_contaminant=True
    )
    audit = run_analyze_synthetic_lethality(cfg, tmp_path)

    assert audit["status"] == "completed"
    audit_path = tmp_path / "data" / "processed" / "sl_resistance_audit.json"
    raw_json = audit_path.read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    # P3: Alteration counts & skipped alterations
    assert parsed["n_alterations_configured"] == 7
    assert parsed["n_alterations_evaluated"] == 6
    skipped = {s["alteration"]: s for s in parsed["skipped_alterations"]}
    assert "ATRX_altered" in skipped
    assert skipped["ATRX_altered"]["n_alt"] == 1
    assert "n_alt=1" in skipped["ATRX_altered"]["reason"]

    # P2: fdr_scope clarity (no cross-panel correction)
    assert "NOT performed cross-panel" in parsed["fdr_scope_note"]
    assert parsed["fdr_threshold"] == 0.05

    # P2: Split positive-control fields (no single 'passed' boolean)
    pc_sum = parsed["positive_controls_summary"]
    assert pc_sum["n_tested"] == 4
    assert pc_sum["n_direction_concordant_unadj"] == 4
    assert pc_sum["n_unadj_p_lt_005"] >= 3
    for key, val in parsed["positive_controls"].items():
        assert "passed" not in val
        for fld in ("direction_concordant_unadj", "unadj_p_lt_005", "direction_concordant_adj", "adj_p_lt_005", "unadj_p", "adj_beta", "adj_p"):
            assert fld in val, f"Missing {fld} in {key}"

    # P2: MDM2_amp vs CDK4_amp co-amplification overlap
    coamp = parsed["coamplification"]["MDM2_amp_vs_CDK4_amp"]
    assert coamp["n_mdm2"] == 6
    assert coamp["n_cdk4"] == 5
    assert coamp["n_shared"] == 4
    assert np.isclose(coamp["jaccard"], 4 / 7)
    assert coamp["shared_model_ids"] == sorted(sarc_ids[:4])

    # Load CSVs & verify zero inf
    sl_df = pd.read_csv(tmp_path / "results" / "sl_genetic_dependencies.csv")
    rc_df = pd.read_csv(tmp_path / "results" / "resistance_crispr_combinations.csv")
    re_df = pd.read_csv(tmp_path / "results" / "resistance_expression_markers.csv")
    for df in (sl_df, rc_df, re_df):
        num = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        assert not np.isinf(num).any()

    # P1-1: ALL adjusted-significant & GW-significant hits MUST be exported despite top_hits_per_pair=2!
    ec = parsed["export_completeness"]
    assert ec["sl_n_missing_gw_sig"] == 0
    assert ec["sl_n_missing_adj_sig"] == 0
    assert ec["resistance_crispr_n_missing_gw_sig"] == 0
    assert ec["resistance_crispr_n_missing_adj_sig"] == 0
    assert ec["resistance_expr_n_missing_panel_sig"] == 0
    assert ec["resistance_expr_n_missing_adj_sig"] == 0

    mdm2_adj_sig_csv = sl_df[
        (sl_df["alteration"] == "MDM2_amp") & (sl_df["bh_fdr_adj"] < 0.05)
    ]
    assert len(mdm2_adj_sig_csv) == parsed["genetic_sl"]["MDM2_amp"]["n_adj_fdr_sig"]
    assert len(mdm2_adj_sig_csv) >= 6
    assert mdm2_adj_sig_csv["selection_reason"].str.contains("adj_fdr").all()

    dox_rc_adj_sig = rc_df[
        (rc_df["screen"] == "PRISM")
        & (rc_df["drug_name"] == "DOXORUBICIN")
        & (rc_df["bh_fdr_subtype_adj"] < 0.05)
    ]
    assert len(dox_rc_adj_sig) == parsed["drug_resistance"]["PRISM:DOXORUBICIN"]["crispr_n_adj_fdr_sig"]
    assert len(dox_rc_adj_sig) >= 4
    assert dox_rc_adj_sig["selection_reason"].str.contains("adj_fdr").all()

    # P2: Small-sample HC3 diagnostics & singleton subtype dropping
    assert (sl_df["adj_n_singletons_dropped"] == 1).all()
    assert (sl_df["adj_n"] <= 23).all()
    assert "max_leverage" in sl_df.columns and "small_sample_hc3_warning" in sl_df.columns
    assert sl_df.loc[sl_df["alteration"] == "MDM2_amp", "small_sample_hc3_warning"].all()
    assert parsed["genetic_sl"]["MDM2_amp"]["small_sample_hc3_warning"] is True
    assert np.isfinite(parsed["genetic_sl"]["MDM2_amp"]["max_leverage"])

    # P2: ACH-001275 QC-excluded sensitivity summary
    qc = parsed["qc_excluded_sensitivity"]
    assert qc["excluded_model_id"] == "ACH-001275"
    assert qc["present_in_crispr_pan_sarcoma"] is True
    assert "PRISM" in qc["present_in_drug_screens"]
    assert "RB1_loss" in qc["sl_alterations_with_change"]
    assert qc["sl_alterations_with_change"]["RB1_loss"]["qc_n_alt"] == (
        qc["sl_alterations_with_change"]["RB1_loss"]["base_n_alt"] - 1
    )
    assert "PRISM:DOXORUBICIN" in qc["drug_resistance_affected_drugs"]
    assert qc["drug_resistance_affected_drugs"]["PRISM:DOXORUBICIN"]["qc_crispr_n"] == 23

    # Sign conventions verified
    dox_txn = rc_df[
        (rc_df["screen"] == "PRISM")
        & (rc_df["drug_name"] == "DOXORUBICIN")
        & (rc_df["gene"] == "TXNRD1")
    ]
    assert len(dox_txn) == 1
    assert dox_txn["spearman_rho"].iloc[0] < -0.8
    assert dox_txn["interpretation"].iloc[0] == "collateral_sensitivity_combo_target_in_resistant"

    dox_abcb1 = re_df[
        (re_df["screen"] == "PRISM")
        & (re_df["drug_name"] == "DOXORUBICIN")
        & (re_df["marker_gene"] == "ABCB1")
    ]
    dox_slfn11 = re_df[
        (re_df["screen"] == "PRISM")
        & (re_df["drug_name"] == "DOXORUBICIN")
        & (re_df["marker_gene"] == "SLFN11")
    ]
    assert dox_abcb1["spearman_rho"].iloc[0] > 0.8
    assert dox_abcb1["interpretation"].iloc[0] == "resistance_associated_marker"
    assert dox_slfn11["spearman_rho"].iloc[0] < -0.8
    assert dox_slfn11["interpretation"].iloc[0] == "sensitivity_associated_marker"
    assert set(re_df["screen"].unique()) == {"PRISM", "CTRPv2", "GDSC2"}

    # TCGA-SARC median log2(RSEM + 1)
    gpx4_sl = sl_df[sl_df["gene"] == "GPX4"]
    if not gpx4_sl.empty:
        assert np.isclose(gpx4_sl["tcga_sarc_median_log2_rsem"].iloc[0], 5.0)
    assert parsed["cohorts"]["tcga_sarc_expression"]["n_genes"] == 2

    png_path = tmp_path / "results" / "sl_resistance_summary.png"
    assert png_path.exists() and png_path.stat().st_size > 5000


def test_dynamic_fdr_threshold_in_audit_and_export(tmp_path: Path) -> None:
    cfg, _ = _build_synthetic_workspace(
        tmp_path, fdr_threshold=0.15, top_hits_per_pair=1, include_qc_contaminant=False
    )
    audit = run_analyze_synthetic_lethality(cfg, tmp_path)
    assert audit["fdr_threshold"] == 0.15
    assert audit["genetic_sl"]["MDM2_amp"]["fdr_threshold"] == 0.15
    assert "n_fdr05_genome_wide" not in audit["genetic_sl"]["MDM2_amp"]
    assert "n_gw_fdr_sig" in audit["genetic_sl"]["MDM2_amp"]
    assert audit["export_completeness"]["sl_n_missing_adj_sig"] == 0
    assert audit["export_completeness"]["resistance_crispr_n_missing_adj_sig"] == 0
    assert audit["qc_excluded_sensitivity"]["present_in_crispr_pan_sarcoma"] is False


def test_empty_safe_fallback_when_files_missing(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    audit = run_analyze_synthetic_lethality(cfg, tmp_path)
    assert audit["status"] == "skipped_missing_prerequisites"
    assert (tmp_path / "results" / "sl_genetic_dependencies.csv").exists()
    assert (tmp_path / "results" / "resistance_crispr_combinations.csv").exists()
    assert (tmp_path / "results" / "resistance_expression_markers.csv").exists()
    assert (tmp_path / "results" / "sl_resistance_summary.png").exists()
    raw_json = (tmp_path / "data" / "processed" / "sl_resistance_audit.json").read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["status"] == "skipped_missing_prerequisites"
