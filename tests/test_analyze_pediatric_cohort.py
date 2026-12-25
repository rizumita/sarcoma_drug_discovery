"""Unit tests for Track C pediatric/AYA Osteosarcoma cohort analysis (`os_target_gdc`)."""

from __future__ import annotations

import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_patient_cohort import get_patient_cohort_required_genes
from sarcoma_drug_discovery.analyze_pediatric_cohort import (
    QC_EXCLUDED_OS_MODEL_IDS,
    _compute_depmap_os_concordance,
    load_target_os_bundle,
    run_analyze_pediatric_cohort,
)
from sarcoma_drug_discovery.config import load_config


def _make_mock_target_os_tables(
    seed: int = 19,
    *,
    include_covariates: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cfg = load_config("config.yaml")
    genes = get_patient_cohort_required_genes(cfg)

    n_pat = 50
    pat_rows = []
    smp_rows = []
    expr_data: dict[str, list[float]] = {}

    for i in range(n_pat):
        pid = f"TARGET-40-P{i:04d}"
        sid = f"{pid}-01A"
        risk = float(rng.normal(0.0, 1.0))
        t_os = float(np.clip(rng.exponential(scale=np.exp(-0.5 * risk + 3.4)), 1.0, 120.0))
        ev_os = int(rng.binomial(1, 0.55))

        pat_row: dict[str, object] = {
            "PATIENT_ID": pid,
            "OS_MONTHS": round(t_os, 2),
            "OS_STATUS": "1:DECEASED" if ev_os else "0:LIVING",
        }
        if include_covariates:
            # First 30 patients have true <18 age in DAYS_TO_BIRTH, while GDC censors AGE=18!
            if i < 30:
                true_age = float(rng.uniform(8.0, 17.2))
                pat_row["DAYS_TO_BIRTH"] = int(round(-true_age * 365.25))
                pat_row["AGE"] = 18
            elif i < 45:
                # Next 15 have valid DAYS_TO_BIRTH >= 18
                true_age = float(rng.uniform(18.5, 32.0))
                pat_row["DAYS_TO_BIRTH"] = int(round(-true_age * 365.25))
                pat_row["AGE"] = int(round(true_age))
            else:
                # Last 5 fall back to AGE
                pat_row["DAYS_TO_BIRTH"] = ""
                pat_row["AGE"] = int(rng.integers(19, 28))
            pat_row["SEX"] = "Male" if i % 2 == 0 else "Female"
        pat_rows.append(pat_row)

        smp_rows.append(
            {
                "PATIENT_ID": pid,
                "SAMPLE_ID": sid,
                "SPECIMEN_TYPE": "Primary Tumor",
                "SAMPLE_TYPE": "Primary",
            }
        )
        # Add duplicate recurrent sample for patient 0 and normal sample for patient 1
        if i == 0:
            smp_rows.append(
                {
                    "PATIENT_ID": pid,
                    "SAMPLE_ID": f"{pid}-02A",
                    "SPECIMEN_TYPE": "Recurrent Tumor",
                    "SAMPLE_TYPE": "Recurrent",
                }
            )
        if i == 1:
            smp_rows.append(
                {
                    "PATIENT_ID": pid,
                    "SAMPLE_ID": f"{pid}-11A",
                    "SPECIMEN_TYPE": "Solid Tissue Normal",
                    "SAMPLE_TYPE": "Normal",
                }
            )

        vals = []
        for g in genes:
            if g in {"PSTK", "SEPSECS", "EEFSEC", "SECISBP2", "TXNRD1", "GPX4"}:
                vals.append(max(0.0, float(np.exp(4.8 + 0.55 * risk + rng.normal(0.0, 0.2)))))
            elif g in {"CD3D", "CD8A", "PTPRC", "CD68", "CD163", "HLA-DRA", "STAT1", "CXCL9", "GZMA", "PRF1"}:
                vals.append(max(0.0, float(np.exp(3.2 - 0.35 * risk + rng.normal(0.0, 0.25)))))
            elif g in {"FAP", "COL1A1", "COL1A2", "COL3A1", "ACTA2", "PDGFRB", "POSTN", "DCN"}:
                vals.append(max(0.0, float(np.exp(5.5 + 0.2 * risk + rng.normal(0.0, 0.25)))))
            else:
                vals.append(max(0.0, float(100.0 + rng.normal(0.0, 15.0))))
        expr_data[sid] = vals
        if i == 0:
            expr_data[f"{pid}-02A"] = [v * 1.2 for v in vals]
        if i == 1:
            expr_data[f"{pid}-11A"] = [v * 0.4 for v in vals]

    expr_df = pd.DataFrame(expr_data)
    expr_df.insert(0, "Entrez_Gene_Id", np.arange(1, len(genes) + 1))
    expr_df.insert(0, "Hugo_Symbol", genes)
    return pd.DataFrame(pat_rows), pd.DataFrame(smp_rows), expr_df


def _write_target_tarball(
    dest: Path,
    pat_df: pd.DataFrame,
    smp_df: pd.DataFrame,
    expr_df: pd.DataFrame,
    meta_fetch: dict[str, object] | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, bytes]] = [
        ("os_target_gdc/data_clinical_patient.txt", pat_df.to_csv(sep="\t", index=False).encode("utf-8")),
        ("os_target_gdc/data_clinical_sample.txt", smp_df.to_csv(sep="\t", index=False).encode("utf-8")),
        ("os_target_gdc/data_mrna_seq_v2_rsem.txt", expr_df.to_csv(sep="\t", index=False).encode("utf-8")),
    ]
    if meta_fetch is not None:
        files.append(("os_target_gdc/meta_fetch.json", json.dumps(meta_fetch).encode("utf-8")))
    with tarfile.open(dest, "w:gz") as tf:
        for name, payload in files:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return dest


def test_load_target_os_bundle_age_rigor_normal_exclusion_and_dedup(tmp_path: Path) -> None:
    pat_df, smp_df, expr_df = _make_mock_target_os_tables()
    tb_path = _write_target_tarball(
        tmp_path / "os_target_gdc.tar.gz",
        pat_df,
        smp_df,
        expr_df,
        meta_fetch={"molecular_profile_id": "os_target_gdc_mrna_seq_tpm", "study_id": "os_target_gdc"},
    )

    clin, expr_log2, meta = load_target_os_bundle(tb_path)
    assert meta["molecular_profile_id"] == "os_target_gdc_mrna_seq_tpm"
    assert meta["expression_transform"] == "log2(clip(TPM, 0) + 1)"
    assert meta["n_normal_samples_excluded"] == 1
    assert meta["n_duplicate_samples_removed"] == 1
    assert meta["n_patients_analyzed"] == 50
    assert expr_log2.shape[0] == 50

    age_sum = meta["age_years_summary"]
    assert age_sum["age_source_counts"]["days_to_birth"] == 45
    assert age_sum["age_source_counts"]["age_fallback"] == 5
    assert age_sum["n_gdc_age18_censored_recovered_via_dtb"] == 30
    assert age_sum["n_pediatric_lt18"] == 30
    assert age_sum["median_years"] < 18.0
    assert (clin["AGE_SOURCE"].isin(["days_to_birth", "age_fallback"])).all()

    # Patient 0 kept primary tumor -01A, not recurrent -02A
    assert clin.loc["TARGET-40-P0000", "SAMPLE_ID"] == "TARGET-40-P0000-01A"


def test_load_target_os_bundle_directory_and_patient_id_with_11(tmp_path: Path) -> None:
    pat_df, smp_df, expr_df = _make_mock_target_os_tables()
    # Rename patient 2 to contain '-11' to ensure no false normal exclusion
    old_pid = "TARGET-40-P0002"
    new_pid = "TARGET-40-11"
    pat_df["PATIENT_ID"] = pat_df["PATIENT_ID"].replace(old_pid, new_pid)
    smp_df["PATIENT_ID"] = smp_df["PATIENT_ID"].replace(old_pid, new_pid)
    smp_df["SAMPLE_ID"] = smp_df["SAMPLE_ID"].str.replace(old_pid, new_pid, regex=False)
    expr_df.columns = [c.replace(old_pid, new_pid) for c in expr_df.columns]

    d = tmp_path / "os_dir"
    d.mkdir()
    pat_df.to_csv(d / "data_clinical_patient.txt", sep="\t", index=False)
    smp_df.to_csv(d / "data_clinical_sample.txt", sep="\t", index=False)
    expr_df.to_csv(d / "data_mrna_seq_v2_rsem.txt", sep="\t", index=False)

    clin, _, meta = load_target_os_bundle(d)
    assert new_pid in clin.index
    assert meta["n_normal_samples_excluded"] == 1
    assert meta["n_patients_analyzed"] == 50


def test_run_analyze_pediatric_cohort_end_to_end_and_tcga_comparison(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    pat_df, smp_df, expr_df = _make_mock_target_os_tables()
    _write_target_tarball(
        tmp_path / "data" / "raw" / "os_target_gdc.tar.gz",
        pat_df,
        smp_df,
        expr_df,
        meta_fetch={"molecular_profile_id": "os_target_gdc_mrna_seq_tpm"},
    )

    # Mock adult TCGA-SARC reference tables in results/
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    tcga_sigs = [
        "selenocysteine_biosynthesis", "seleno_core", "gpx4_ferroptosis_defense",
        "fes_cluster_biogenesis", "emc_complex", "mesenchymal_emt", "proliferation_score",
        "gpx4_single_gene", "slfn11_single_gene", "emc2_single_gene", "mmgt1_single_gene",
        "immune_t_cell_cytolytic", "immune_macrophage_myeloid", "immune_ifng_response",
        "stromal_caf_ecm", "immune_composite",
    ]
    pd.DataFrame(
        [
            {"signature": s, "subtype": "all_tcga_sarc", "mean_log2_expr": 5.0 + 0.3 * idx}
            for idx, s in enumerate(tcga_sigs)
        ]
    ).to_csv(res_dir / "patient_tcga_sarc_pathway_scores.csv", index=False)

    primary_sigs = tcga_sigs[:11]
    tme_targets = tcga_sigs[11:] + ["proliferation_score"]
    tme_rows = []
    for p in primary_sigs:
        for t in tme_targets:
            if p == t:
                continue
            tme_rows.append(
                {
                    "primary_signature": p,
                    "tme_or_confounder": t,
                    "spearman_rho": 0.25 if t == "stromal_caf_ecm" else -0.15,
                    "subtype_adj_beta": 0.22 if t == "stromal_caf_ecm" else -0.12,
                    "subtype_adj_p": 0.01,
                    "panel_bh_fdr_subtype_adj": 0.05,
                }
            )
    pd.DataFrame(tme_rows).to_csv(res_dir / "patient_tcga_sarc_tme_correlations.csv", index=False)

    audit = run_analyze_pediatric_cohort(cfg, tmp_path)
    assert audit["source_present"] is True
    assert audit["n_pathway_rows"] == 16
    assert audit["n_survival_rows"] == 16
    assert audit["n_tme_corr_rows"] == 65
    assert audit["pathway_rank_vs_tcga_sarc"]["n_shared_signatures"] == 16
    assert audit["tme_concordance_vs_tcga_sarc"]["n_pairs_compared"] == 65
    assert "Osteosarcoma ONLY" in audit["pediatric_scope_note"]
    assert "Cross-platform" in audit["cross_platform_note"]
    assert "purity" in audit["bulk_purity_limitation_note"]

    # Check output files and zero inf
    pw_df = pd.read_csv(res_dir / "pediatric_target_os_pathway_summary.csv")
    sv_df = pd.read_csv(res_dir / "pediatric_target_os_survival.csv")
    tm_df = pd.read_csv(res_dir / "pediatric_target_os_tme_correlations.csv")
    assert (res_dir / "pediatric_target_os_summary.png").stat().st_size > 1000
    assert (tmp_path / "data" / "processed" / "pediatric_cohort_audit.json").exists()

    for df in (pw_df, sv_df, tm_df):
        num = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        assert not np.isinf(num).any()

    assert pw_df["target_os_expr_rank"].notna().all()
    assert pw_df["tcga_sarc_expr_rank"].notna().all()
    assert (sv_df["endpoint"] == "OS").all()
    assert (sv_df["adj_covariates"] == "age_years_z+sex_male").any()
    assert sv_df["fdr_scope"].str.contains("TARGET-OS:OS:").any()
    assert not ((tm_df["primary_signature"] == tm_df["tme_or_confounder"]).any())


def test_survival_never_falls_back_to_univariate_when_covariates_missing(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    pat_df, smp_df, expr_df = _make_mock_target_os_tables(include_covariates=False)
    _write_target_tarball(
        tmp_path / "data" / "raw" / "os_target_gdc.tar.gz",
        pat_df,
        smp_df,
        expr_df,
    )

    audit = run_analyze_pediatric_cohort(cfg, tmp_path)
    assert audit["source_present"] is True
    sv_df = pd.read_csv(tmp_path / "results" / "pediatric_target_os_survival.csv")
    ev = sv_df[sv_df["status"] == "evaluated"]
    assert not ev.empty
    assert (ev["adj_covariates"] == "none").all()
    assert ev["adj_hr"].isna().all()
    assert ev["adj_p"].isna().all()
    assert ev["adj_n"].isna().all()
    assert ev["uni_hr"].notna().any()


def test_depmap_os_concordance_reports_qc_excluded_and_all_os(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    genes = get_patient_cohort_required_genes(cfg)
    rng = np.random.default_rng(42)

    base_expr = rng.uniform(2.0, 9.0, size=len(genes))
    expr_target_os = pd.DataFrame(
        np.tile(base_expr, (10, 1)) + rng.normal(0.0, 0.2, size=(10, len(genes))),
        index=[f"P{i}" for i in range(10)],
        columns=genes,
    )
    raw_target = pd.DataFrame({"seleno_core": np.full(10, 5.0)}, index=expr_target_os.index)

    # 4 DepMap OS lines: 2 sibling lines from PT-SIB, 1 distinct line, and contaminant ACH-001275
    model_df = pd.DataFrame(
        [
            {"ModelID": "ACH-000001", "PatientID": "PT-SIB", "OncotreePrimaryDisease": "Osteosarcoma"},
            {"ModelID": "ACH-000002", "PatientID": "PT-SIB", "OncotreePrimaryDisease": "Osteosarcoma"},
            {"ModelID": "ACH-000003", "PatientID": "PT-B", "OncotreePrimaryDisease": "Osteosarcoma"},
            {"ModelID": "ACH-001275", "PatientID": "PT-CONTAM", "OncotreePrimaryDisease": "Osteosarcoma"},
            {"ModelID": "ACH-009999", "PatientID": "PT-LUNG", "OncotreePrimaryDisease": "Lung Adenocarcinoma"},
        ]
    )
    dm_mat = pd.DataFrame(
        [
            base_expr + rng.normal(0.0, 0.1, size=len(genes)),
            base_expr + rng.normal(0.0, 0.1, size=len(genes)),
            base_expr + rng.normal(0.0, 0.1, size=len(genes)),
            -base_expr + 10.0,  # opposite profile for contaminant
            rng.uniform(0.0, 10.0, size=len(genes)),
        ],
        index=["ACH-000001", "ACH-000002", "ACH-000003", "ACH-001275", "ACH-009999"],
        columns=[f"{g} ({i+1})" for i, g in enumerate(genes)],
    )
    dm_mat.index.name = "ModelID"
    model_df.to_csv(tmp_path / "Model.csv", index=False)
    dm_mat.to_csv(tmp_path / "OmicsExpressionProteinCodingGenesTPMLogp1.csv")

    res = _compute_depmap_os_concordance(expr_target_os, raw_target, cfg, tmp_path)
    assert res["available"] is True
    assert res["qc_excluded"]["n_depmap_before_dedup"] == 3
    assert res["qc_excluded"]["n_depmap_duplicates_removed"] == 1
    assert res["qc_excluded"]["n_depmap"] == 2
    assert res["qc_excluded"]["excluded_model_ids"] == list(QC_EXCLUDED_OS_MODEL_IDS)
    assert res["all_os"]["n_depmap_before_dedup"] == 4
    assert res["all_os"]["n_depmap_duplicates_removed"] == 1
    assert res["all_os"]["n_depmap"] == 3
    assert res["qc_excluded"]["spearman_rho"] > res["all_os"]["spearman_rho"]


def test_survival_suppressed_when_no_censoring_times(tmp_path: Path) -> None:
    """Mirror real cBioPortal os_target_gdc defect: 0:LIVING patients lack OS_MONTHS."""
    cfg = load_config("config.yaml")
    pat_df, smp_df, expr_df = _make_mock_target_os_tables(seed=23)
    # Remove OS_MONTHS for all living patients (death-only follow-up defect)
    pat_df.loc[pat_df["OS_STATUS"] == "0:LIVING", "OS_MONTHS"] = np.nan
    _write_target_tarball(
        tmp_path / "data" / "raw" / "os_target_gdc.tar.gz",
        pat_df,
        smp_df,
        expr_df,
        meta_fetch={"molecular_profile_id": "os_target_gdc_mrna_seq_tpm"},
    )

    audit = run_analyze_pediatric_cohort(cfg, tmp_path)
    os_ep = audit["endpoint_summary"]["OS"]
    assert os_ep["censoring_ok"] is False
    assert os_ep["n_censored"] == 0
    assert os_ep["n_living_with_time"] == 0
    assert os_ep["living_time_completeness"] == 0.0
    assert os_ep["n_living_missing_time"] == os_ep["n_living"]
    assert os_ep["survival_models_run"] == 0
    assert audit["survival_models_run"] == 0

    sv_df = pd.read_csv(tmp_path / "results" / "pediatric_target_os_survival.csv")
    assert sv_df["status"].str.startswith("invalid_no_censoring_time").all()
    assert sv_df["uni_hr"].isna().all()
    assert sv_df["adj_hr"].isna().all()
    assert sv_df["logrank_p"].isna().all()
    assert (sv_df["living_time_completeness"] == 0.0).all()
    assert sv_df["vital_status_diff_z_dec_vs_liv"].notna().all()
    assert (tmp_path / "results" / "pediatric_target_os_summary.png").stat().st_size > 1000


def test_survival_suppressed_on_partial_censoring_time(tmp_path: Path) -> None:
    """Suppress survival models when n_censored < 5 or living_time_completeness < 0.5."""
    cfg = load_config("config.yaml")
    pat_df, smp_df, expr_df = _make_mock_target_os_tables(seed=29)
    liv_idx = pat_df.index[pat_df["OS_STATUS"] == "0:LIVING"].tolist()
    assert len(liv_idx) >= 6
    # Leave only 1 living patient with OS_MONTHS (both < 5 and < 0.5 completeness)
    pat_df.loc[liv_idx[1:], "OS_MONTHS"] = np.nan
    _write_target_tarball(
        tmp_path / "data" / "raw" / "os_target_gdc.tar.gz",
        pat_df,
        smp_df,
        expr_df,
        meta_fetch={"molecular_profile_id": "os_target_gdc_mrna_seq_tpm"},
    )

    audit = run_analyze_pediatric_cohort(cfg, tmp_path)
    os_ep = audit["endpoint_summary"]["OS"]
    assert os_ep["n_censored"] == 1
    assert os_ep["n_living_with_time"] == 1
    assert os_ep["living_time_completeness"] < 0.5
    assert os_ep["censoring_ok"] is False
    assert os_ep["survival_models_run"] == 0
    assert audit["survival_models_run"] == 0
    assert "incomplete censoring" in os_ep["note"].lower()

    sv_df = pd.read_csv(tmp_path / "results" / "pediatric_target_os_survival.csv")
    assert sv_df["status"].str.startswith("invalid_incomplete_censoring_time").all()
    assert sv_df["uni_hr"].isna().all()
    assert sv_df["adj_hr"].isna().all()
    assert sv_df["logrank_p"].isna().all()


def test_survival_passes_when_censoring_sufficient_and_models_run_count(tmp_path: Path) -> None:
    """When n_censored >= 5 and living_time_completeness >= 0.5, survival models run and count matches CSV."""
    cfg = load_config("config.yaml")
    pat_df, smp_df, expr_df = _make_mock_target_os_tables(seed=31)
    # Remove OS_MONTHS for just 20% of living patients (completeness = ~0.8 >= 0.5, n_censored >= 5)
    liv_idx = pat_df.index[pat_df["OS_STATUS"] == "0:LIVING"].tolist()
    n_drop = max(1, len(liv_idx) // 5)
    pat_df.loc[liv_idx[:n_drop], "OS_MONTHS"] = np.nan
    _write_target_tarball(
        tmp_path / "data" / "raw" / "os_target_gdc.tar.gz",
        pat_df,
        smp_df,
        expr_df,
        meta_fetch={"molecular_profile_id": "os_target_gdc_mrna_seq_tpm"},
    )

    audit = run_analyze_pediatric_cohort(cfg, tmp_path)
    sv_df = pd.read_csv(tmp_path / "results" / "pediatric_target_os_survival.csv")
    expected_run = int((sv_df["status"] == "evaluated").sum())
    os_ep = audit["endpoint_summary"]["OS"]
    assert os_ep["n_censored"] >= 5
    assert os_ep["living_time_completeness"] >= 0.5
    assert os_ep["censoring_ok"] is True
    assert expected_run > 0
    assert os_ep["survival_models_run"] == expected_run
    assert audit["survival_models_run"] == expected_run


def test_status_specific_survival_time_fallback(tmp_path: Path) -> None:
    """Deceased patients never fall back to follow-up; living patients never use DAYS_TO_DEATH."""
    pat_df, smp_df, expr_df = _make_mock_target_os_tables(seed=37)
    pat_df = pat_df.drop(columns=["OS_MONTHS"])
    pat_df["DAYS_TO_DEATH"] = np.nan
    pat_df["DAYS_LAST_FOLLOWUP"] = np.nan
    # P0000 deceased with ONLY DAYS_LAST_FOLLOWUP -> OS_MONTHS must stay NaN
    pat_df.loc[0, "OS_STATUS"] = "1:DECEASED"
    pat_df.loc[0, "DAYS_LAST_FOLLOWUP"] = 400.0
    # P0001 deceased with DAYS_TO_DEATH -> OS_MONTHS = 304.375 / 30.4375 = 10.0
    pat_df.loc[1, "OS_STATUS"] = "1:DECEASED"
    pat_df.loc[1, "DAYS_TO_DEATH"] = 304.375
    # P0002 living with ONLY DAYS_TO_DEATH -> OS_MONTHS must stay NaN
    pat_df.loc[2, "OS_STATUS"] = "0:LIVING"
    pat_df.loc[2, "DAYS_TO_DEATH"] = 500.0
    # P0003 living with DAYS_LAST_FOLLOWUP -> OS_MONTHS = 608.75 / 30.4375 = 20.0
    pat_df.loc[3, "OS_STATUS"] = "0:LIVING"
    pat_df.loc[3, "DAYS_LAST_FOLLOWUP"] = 608.75

    tb_path = _write_target_tarball(tmp_path / "os_fallback.tar.gz", pat_df, smp_df, expr_df)
    clin, _, _ = load_target_os_bundle(tb_path)
    assert pd.isna(clin.loc["TARGET-40-P0000", "OS_MONTHS"])
    assert math.isclose(float(clin.loc["TARGET-40-P0001", "OS_MONTHS"]), 10.0, rel_tol=1e-6)
    assert pd.isna(clin.loc["TARGET-40-P0002", "OS_MONTHS"])
    assert math.isclose(float(clin.loc["TARGET-40-P0003", "OS_MONTHS"]), 20.0, rel_tol=1e-6)


def test_depmap_os_concordance_statistic_unit_metadata(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    genes = get_patient_cohort_required_genes(cfg)
    rng = np.random.default_rng(7)
    base_expr = rng.uniform(2.0, 9.0, size=len(genes))
    expr_target_os = pd.DataFrame(
        np.tile(base_expr, (6, 1)),
        index=[f"P{i}" for i in range(6)],
        columns=genes,
    )
    raw_target = pd.DataFrame({"seleno_core": np.full(6, 5.0)}, index=expr_target_os.index)
    model_df = pd.DataFrame(
        [
            {"ModelID": "ACH-000001", "PatientID": "PT-A", "OncotreePrimaryDisease": "Osteosarcoma"},
            {"ModelID": "ACH-000002", "PatientID": "PT-B", "OncotreePrimaryDisease": "Osteosarcoma"},
        ]
    )
    dm_mat = pd.DataFrame(
        [base_expr + 0.1, base_expr - 0.1],
        index=["ACH-000001", "ACH-000002"],
        columns=[f"{g} ({i+1})" for i, g in enumerate(genes)],
    )
    dm_mat.index.name = "ModelID"
    model_df.to_csv(tmp_path / "Model.csv", index=False)
    dm_mat.to_csv(tmp_path / "OmicsExpressionProteinCodingGenesTPMLogp1.csv")

    res = _compute_depmap_os_concordance(expr_target_os, raw_target, cfg, tmp_path)
    assert res["statistic_unit"] == "across_genes_cohort_median"
    assert "not patient-level" in res["statistic_unit_note"].lower()
    assert res["qc_excluded"]["statistic_unit"] == "across_genes_cohort_median"
    assert res["all_os"]["statistic_unit"] == "across_genes_cohort_median"


def test_missing_tarball_empty_safe_fallback(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    audit = run_analyze_pediatric_cohort(cfg, tmp_path)
    assert audit["source_present"] is False
    assert audit["n_pathway_rows"] == 0
    assert audit["n_survival_rows"] == 0
    assert audit["n_tme_corr_rows"] == 0
    assert (tmp_path / "results" / "pediatric_target_os_pathway_summary.csv").exists()
    assert (tmp_path / "results" / "pediatric_target_os_survival.csv").exists()
    assert (tmp_path / "results" / "pediatric_target_os_tme_correlations.csv").exists()
    assert (tmp_path / "results" / "pediatric_target_os_summary.png").exists()
    # Strict RFC 8259 JSON check (no NaN/Inf)
    parsed = json.loads((tmp_path / "data" / "processed" / "pediatric_cohort_audit.json").read_text(encoding="utf-8"))
    assert parsed["source_present"] is False
    assert not any(isinstance(v, float) and math.isinf(v) for v in parsed.values())
