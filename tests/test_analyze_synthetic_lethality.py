"""Unit tests for Track A: genetic synthetic lethality and drug resistance combinations."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sarcoma_drug_discovery.analyze_synthetic_lethality import (
    RESISTANCE_EXPRESSION_MARKERS,
    _build_subtype_design,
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


def _build_synthetic_workspace(tmp_path: Path) -> tuple[PipelineConfig, list[str]]:
    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    n_sarc = 24
    sarc_ids = [f"ACH-S{i:03d}" for i in range(n_sarc)]
    ctrl_ids = [f"ACH-C{i:03d}" for i in range(20)]

    # Include a singleton subtype ("Chordoma-like") to verify singleton dropping in HC3 OLS.
    subtypes = (
        ["Liposarcoma"] * 8
        + ["Osteosarcoma"] * 8
        + ["Ewing Sarcoma"] * 7
        + ["SingletonSubtype"]
    )
    model_rows = []
    for mid, sub in zip(sarc_ids, subtypes):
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
                "Sex": "Male" if int(mid[-1]) % 2 == 0 else "Female",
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
    # - MDM2_amp in first 6 lines
    # - RB1_loss in lines 8..13
    # - TP53_altered in even lines
    mdm2_amp_mask = np.array([i < 6 for i in range(n_sarc)])
    rb1_loss_mask = np.array([8 <= i < 14 for i in range(n_sarc)])
    tp53_alt_mask = np.array([i % 2 == 0 for i in range(n_sarc)])

    cn_df = pd.DataFrame(
        {
            "ModelID": sarc_ids,
            "MDM2 (4193)": np.where(mdm2_amp_mask, 10.0, 2.0),
            "CDK4 (1019)": np.full(n_sarc, 2.0),
            "MYC (4609)": np.full(n_sarc, 2.0),
            "TP53 (7157)": np.full(n_sarc, 2.0),
            "RB1 (5925)": np.where(rb1_loss_mask, 0.0, 2.0),
            "CDKN2A (1029)": np.full(n_sarc, 2.0),
        }
    )
    cn_df.to_csv(raw_dir / "OmicsAbsoluteCNGene.csv", index=False)

    dam_df = pd.DataFrame(
        {
            "ModelID": sarc_ids,
            "TP53 (7157)": np.where(tp53_alt_mask, 1.0, 0.0),
            "RB1 (5925)": np.where(rb1_loss_mask, 1.0, 0.0),
            "CDKN2A (1029)": np.zeros(n_sarc),
            "ATRX (546)": np.zeros(n_sarc),
        }
    )
    dam_df.to_csv(raw_dir / "OmicsSomaticMutationsMatrixDamaging.csv", index=False)
    dam_df.to_csv(raw_dir / "OmicsSomaticMutationsMatrixHotspot.csv", index=False)

    # CRISPR matrix with strong positive controls & a strong collateral-sensitivity gene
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
    ] + [f"BG{i}" for i in range(40)]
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

    # PRISM DOXORUBICIN resistance metric (higher = more resistant)
    dox_lfc = rng.normal(-0.5, 0.8, size=n_sarc)
    # Strong collateral sensitivity: higher DOX LFC -> lower TXNRD1 Chronos (negative rho)
    crispr_vals[:, g_idx["TXNRD1"]] = -0.5 - 0.65 * dox_lfc + rng.normal(0.0, 0.12, size=n_sarc)

    crispr_df = pd.DataFrame(
        crispr_vals,
        index=sarc_ids,
        columns=[f"{g} ({100 + i})" for i, g in enumerate(genes)],
    )
    crispr_df.index.name = "ModelID"
    crispr_df.to_csv(proc_dir / "crispr_matrix.csv")

    # Expression matrix (proliferation genes + resistance expression markers)
    expr_genes = sorted(
        set(RESISTANCE_EXPRESSION_MARKERS)
        | {"MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1"}
    )
    expr_vals = rng.normal(3.0, 0.8, size=(n_sarc, len(expr_genes)))
    e_idx = {g: i for i, g in enumerate(expr_genes)}
    # ABCB1 high expression -> DOX resistance (positive rho)
    expr_vals[:, e_idx["ABCB1"]] = 2.5 + 1.4 * dox_lfc + rng.normal(0.0, 0.25, size=n_sarc)
    # SLFN11 high expression -> DOX sensitivity (negative rho)
    expr_vals[:, e_idx["SLFN11"]] = 4.0 - 1.2 * dox_lfc + rng.normal(0.0, 0.25, size=n_sarc)

    expr_df = pd.DataFrame(
        expr_vals,
        index=sarc_ids,
        columns=[f"{g} ({500 + i})" for i, g in enumerate(expr_genes)],
    )
    expr_df.index.name = "ModelID"
    expr_df.to_csv(raw_dir / "OmicsExpressionProteinCodingGenesTPMLogp1.csv")

    # PRISM matrix & meta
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

    # Mock CTRPv2 CSV (polarity auc lower = more sensitive; higher = more resistant)
    ctrp_rows = []
    for i, mid in enumerate(sarc_ids):
        ctrp_rows.append(
            {
                "cell_line_name": f"CELL_{mid}",
                "rrid": f"CVCL_{mid}",
                "drug_name": "1S,3R-RSL-3",
                "auc": 0.4 + 0.02 * i,
            }
        )
    pd.DataFrame(ctrp_rows).to_csv(raw_dir / "CTRPv2.csv", index=False)

    # Mock GDSC2 CSV
    gdsc_rows = []
    for i, mid in enumerate(sarc_ids):
        gdsc_rows.append(
            {
                "CELL_LINE_NAME": f"CELL_{mid}",
                "DRUG_NAME": "Olaparib",
                "AUC": 0.5 + 0.015 * i,
                "LN_IC50": -0.5 + 0.05 * i,
            }
        )
    pd.DataFrame(gdsc_rows).to_csv(raw_dir / "GDSC2.csv", index=False)

    # Mock TCGA-SARC tarball (curated genes)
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
                "biomarkers": {"min_group_size": 4, "min_corr_samples": 10},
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
    # intercept + 1 dummy (2 subtypes) + proliferation = 3 cols
    assert Z.shape == (5, 3)


def test_fisher_ci95_and_spearman_match_scipy_with_zero_inf() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=18)
    x[0] = x[1]  # tie
    Y = rng.normal(size=(18, 4))
    Y[:, 0] = x * 2.0  # perfect +1
    Y[:, 1] = -x * 3.0  # perfect -1
    Y[:, 2] = 5.0  # constant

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
    cfg, _ = _build_synthetic_workspace(tmp_path)
    audit = run_analyze_synthetic_lethality(cfg, tmp_path)

    assert audit["status"] == "completed"
    # Verify strict JSON roundtrip (no NaN/Inf)
    audit_path = tmp_path / "data" / "processed" / "sl_resistance_audit.json"
    raw_json = audit_path.read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["positive_controls_summary"]["n_tested"] == 4
    assert parsed["positive_controls_summary"]["n_passed"] == 4

    # Positive controls verified in audit
    pc = parsed["positive_controls"]
    assert pc["MDM2_amp->MDM2"]["mean_diff"] < -0.5
    assert pc["MDM2_amp->CDK4"]["mean_diff"] < -0.5
    assert pc["RB1_loss->CDK4"]["mean_diff"] > 0.5
    assert pc["RB1_loss->CDK6"]["mean_diff"] > 0.5

    # Check CSV outputs and zero inf
    sl_df = pd.read_csv(tmp_path / "results" / "sl_genetic_dependencies.csv")
    rc_df = pd.read_csv(tmp_path / "results" / "resistance_crispr_combinations.csv")
    re_df = pd.read_csv(tmp_path / "results" / "resistance_expression_markers.csv")
    for df in (sl_df, rc_df, re_df):
        num = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        assert not np.isinf(num).any()

    # Singleton subtype dropped in SL HC3 OLS
    assert (sl_df["adj_n_singletons_dropped"] == 1).all()
    assert (sl_df["adj_n"] <= 23).all()

    # TCGA-SARC median log2(RSEM + 1) mapped correctly: log2(31+1)=5.0, log2(15+1)=4.0
    gpx4_sl = sl_df[sl_df["gene"] == "GPX4"]
    if not gpx4_sl.empty:
        assert np.isclose(gpx4_sl["tcga_sarc_median_log2_rsem"].iloc[0], 5.0)
    assert parsed["cohorts"]["tcga_sarc_expression"]["n_genes"] == 2

    # Collateral sensitivity sign convention verified
    dox_txn = rc_df[
        (rc_df["screen"] == "PRISM")
        & (rc_df["drug_name"] == "DOXORUBICIN")
        & (rc_df["gene"] == "TXNRD1")
    ]
    assert len(dox_txn) == 1
    assert dox_txn["spearman_rho"].iloc[0] < -0.8
    assert dox_txn["interpretation"].iloc[0] == "collateral_sensitivity_combo_target_in_resistant"

    # Expression resistance markers sign convention verified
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

    # CTRPv2 & GDSC2 focal drugs evaluated
    assert set(re_df["screen"].unique()) == {"PRISM", "CTRPv2", "GDSC2"}

    # PNG generated and non-empty
    png_path = tmp_path / "results" / "sl_resistance_summary.png"
    assert png_path.exists() and png_path.stat().st_size > 5000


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
