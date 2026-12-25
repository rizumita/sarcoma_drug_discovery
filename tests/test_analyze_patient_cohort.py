"""Unit tests for Phase 3B TCGA-SARC patient cohort analysis."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.analyze_patient_cohort import (
    compute_signature_scores,
    compute_survival_table,
    compute_tme_correlations_table,
    get_patient_cohort_required_genes,
    load_tcga_sarc_bundle,
    run_analyze_patient_cohort,
)
from sarcoma_drug_discovery.config import load_config


def _make_mock_tcga_tables(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cfg = load_config("config.yaml")
    genes = get_patient_cohort_required_genes(cfg)

    n_pat = 60
    subtypes = (
        [("Leiomyosarcoma", "LMS")] * 20
        + [("Dedifferentiated Liposarcoma", "DDLS")] * 20
        + [("Undifferentiated Pleomorphic Sarcoma/Malignant Fibrous Histiocytoma", "MFH")] * 18
        + [("Desmoid/Aggressive Fibromatosis", "DES")] * 2
    )
    pat_rows = []
    smp_rows = []
    expr_data: dict[str, list[float]] = {}

    for i in range(n_pat):
        pid = f"TCGA-XX-{i:04d}"
        sid = f"{pid}-01"
        ctd, onco = subtypes[i]
        # Drive a real OS hazard effect with GPX4/seleno genes + subtype shift
        risk_latent = float(rng.normal(0.0, 1.0))
        t_os = float(np.clip(rng.exponential(scale=np.exp(-0.55 * risk_latent + 3.2)), 0.5, 120.0))
        ev_os = int(rng.binomial(1, 0.7))
        t_pfs = float(max(0.5, t_os * rng.uniform(0.4, 1.0)))
        ev_pfs = int(1 if ev_os == 1 else rng.binomial(1, 0.45))

        pat_rows.append(
            {
                "PATIENT_ID": pid,
                "AGE": int(rng.integers(35, 80)),
                "SEX": "Male" if i % 2 == 0 else "Female",
                "OS_MONTHS": round(t_os, 2),
                "OS_STATUS": "1:DECEASED" if ev_os else "0:LIVING",
                "PFS_MONTHS": round(t_pfs, 2),
                "PFS_STATUS": "1:PROGRESSION" if ev_pfs else "0:CENSORED",
                "SUBTYPE": f"SARC_{onco}",
            }
        )
        smp_rows.append(
            {
                "PATIENT_ID": pid,
                "SAMPLE_ID": sid,
                "SAMPLE_TYPE": "Primary",
                "CANCER_TYPE_DETAILED": ctd,
                "ONCOTREE_CODE": onco,
            }
        )

        # Duplicate non-primary sample for patient 0 and normal sample for patient 1
        if i == 0:
            smp_rows.append(
                {
                    "PATIENT_ID": pid,
                    "SAMPLE_ID": f"{pid}-02",
                    "SAMPLE_TYPE": "Recurrent",
                    "CANCER_TYPE_DETAILED": ctd,
                    "ONCOTREE_CODE": onco,
                }
            )
        if i == 1:
            smp_rows.append(
                {
                    "PATIENT_ID": pid,
                    "SAMPLE_ID": f"{pid}-11",
                    "SAMPLE_TYPE": "Solid Tissue Normal",
                    "CANCER_TYPE_DETAILED": ctd,
                    "ONCOTREE_CODE": onco,
                }
            )

        sub_shift = 1.5 if onco == "MFH" else (-1.0 if onco == "DDLS" else 0.0)
        vals = []
        for g in genes:
            base = 200.0 + float(rng.normal(0.0, 20.0))
            if g in {"PSTK", "SEPSECS", "EEFSEC", "SECISBP2", "TXNRD1", "GPX4"}:
                vals.append(max(0.0, float(np.exp(5.0 + 0.6 * risk_latent + 0.3 * sub_shift + rng.normal(0.0, 0.25)))))
            elif g in {"CD3D", "CD3E", "CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "IFNG", "CD68", "CD163", "CSF1R", "ITGAM", "MARCO", "MRC1", "STAT1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA", "PTPRC"}:
                # Pure subtype confounding with EMT (no within-subtype correlation)
                vals.append(max(0.0, float(np.exp(4.0 + 0.9 * sub_shift + rng.normal(0.0, 0.2)))))
            elif g in {"ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "TWIST2", "VIM", "FN1"}:
                vals.append(max(0.0, float(np.exp(4.0 + 0.9 * sub_shift + rng.normal(0.0, 0.2)))))
            else:
                vals.append(max(0.0, base))
        expr_data[sid] = vals
        if i == 0:
            expr_data[f"{pid}-02"] = [v * 1.1 for v in vals]
        if i == 1:
            expr_data[f"{pid}-11"] = [v * 0.5 for v in vals]

    expr_df = pd.DataFrame(expr_data)
    expr_df.insert(0, "Entrez_Gene_Id", np.arange(1, len(genes) + 1))
    expr_df.insert(0, "Hugo_Symbol", genes)
    return pd.DataFrame(pat_rows), pd.DataFrame(smp_rows), expr_df


def _write_tarball(dest: Path, pat_df: pd.DataFrame, smp_df: pd.DataFrame, expr_df: pd.DataFrame) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = [
        ("sarc_mock/data_clinical_patient.txt", pat_df.to_csv(sep="\t", index=False).encode("utf-8")),
        ("sarc_mock/data_clinical_sample.txt", smp_df.to_csv(sep="\t", index=False).encode("utf-8")),
        ("sarc_mock/data_mrna_seq_v2_rsem.txt", expr_df.to_csv(sep="\t", index=False).encode("utf-8")),
    ]
    with tarfile.open(dest, "w:gz") as tf:
        for name, payload in files:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return dest


def test_load_tcga_sarc_bundle_tarball_and_dir_dedup_and_exclusions(tmp_path) -> None:
    cfg = load_config("config.yaml")
    pat_df, smp_df, expr_df = _make_mock_tcga_tables()
    tb_path = _write_tarball(tmp_path / "mock.tar.gz", pat_df, smp_df, expr_df)

    clin, expr_log2, meta = load_tcga_sarc_bundle(
        tb_path,
        exclude_primary_diseases=cfg.cohort.exclude_primary_diseases,
    )
    assert meta["expression_transform"] == "log2(clip(RSEM, 0) + 1)"
    assert meta["n_normal_samples_excluded"] == 1
    assert meta["n_duplicate_samples_removed"] == 1
    assert meta["n_excluded_non_sarcoma_histology"] == 2
    assert meta["n_patients_analyzed"] == 58
    assert clin.index.is_unique
    assert list(clin.index) == list(expr_log2.index)
    assert "Desmoid" not in set(clin["SUBTYPE_HARMONIZED"])
    # Patient 0 kept primary -01 over recurrent -02
    assert clin.loc["TCGA-XX-0000", "SAMPLE_ID"] == "TCGA-XX-0000-01"

    # Also verify directory loading produces identical patient set
    d = tmp_path / "unpacked"
    d.mkdir()
    pat_df.to_csv(d / "data_clinical_patient.txt", sep="\t", index=False)
    smp_df.to_csv(d / "data_clinical_sample.txt", sep="\t", index=False)
    expr_df.to_csv(d / "data_mrna_seq_v2_rsem.txt", sep="\t", index=False)
    clin_d, expr_d, meta_d = load_tcga_sarc_bundle(
        d,
        exclude_primary_diseases=cfg.cohort.exclude_primary_diseases,
    )
    assert list(clin_d.index) == list(clin.index)
    assert meta_d["n_patients_analyzed"] == 58
    assert np.allclose(expr_d.to_numpy(dtype=float), expr_log2.to_numpy(dtype=float), equal_nan=True)


def test_survival_and_subtype_adjusted_tme_correlations(tmp_path) -> None:
    cfg = load_config("config.yaml")
    pat_df, smp_df, expr_df = _make_mock_tcga_tables(seed=11)
    tb_path = _write_tarball(tmp_path / "mock.tar.gz", pat_df, smp_df, expr_df)
    clin, expr_log2, _ = load_tcga_sarc_bundle(
        tb_path,
        exclude_primary_diseases=cfg.cohort.exclude_primary_diseases,
    )
    z_df, _, sig_meta = compute_signature_scores(expr_log2, cfg)

    sv = compute_survival_table(clin, z_df, sig_meta, cfg)
    assert not sv.empty
    num_sv = sv.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    assert not np.isinf(num_sv).any()

    os_sel = sv[(sv["endpoint"] == "OS") & (sv["signature"] == "seleno_core")].iloc[0]
    assert os_sel["status"] == "evaluated"
    assert float(os_sel["uni_hr"]) > 1.0
    assert float(os_sel["adj_hr"]) > 1.0
    assert pd.notna(os_sel["tme_adj_hr"])
    assert pd.notna(os_sel["panel_bh_fdr_adj"])
    assert "targeted_panel_BH_FDR (TCGA-SARC:OS:primary_pathway" in str(os_sel["fdr_scope"])
    assert pd.notna(os_sel["ph_schoenfeld_p"])

    tme = compute_tme_correlations_table(clin, z_df, sig_meta, cfg)
    assert not tme.empty
    num_tme = tme.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    assert not np.isinf(num_tme).any()

    # EMT vs immune_composite was purely subtype-driven: raw rho strong, subtype-adj beta attenuated
    emt_imm = tme[(tme["primary_signature"] == "mesenchymal_emt") & (tme["tme_or_confounder"] == "immune_composite")].iloc[0]
    assert abs(float(emt_imm["spearman_rho"])) > 0.7
    assert abs(float(emt_imm["subtype_adj_beta"])) < 0.25


def test_missing_tarball_safe_fallback(tmp_path) -> None:
    cfg = load_config("config.yaml")
    cfg.data.files.tcga_sarc_tarball.filename = "missing_tcga.tar.gz"
    audit = run_analyze_patient_cohort(cfg, tmp_path)
    assert audit["enabled"] is True
    assert audit["source_present"] is False
    for fname in audit["output_files"].values():
        p = tmp_path / "results" / fname
        assert p.exists() and p.stat().st_size > 0
    assert (tmp_path / "data" / "processed" / "patient_cohort_audit.json").exists()
