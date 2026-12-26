"""Unit tests for Item 3: scRNA-seq Malignant-vs-TME dissection and TME-stripping."""

from __future__ import annotations

import gzip
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.io import mmwrite

from sarcoma_drug_discovery.analyze_scrna_dissection import (
    OS_LINEAGE_MARKERS,
    CohortPseudoBulk,
    StatelessZScoreLogReg,
    _apply_bh_fdr,
    _canonical_patient_id_gse131309,
    _compute_log2_cp10k,
    _paired_wilcoxon,
    _write_strict_json,
    build_compartment_expression_table,
    load_gse131309_cohort,
    load_gse152048_cohort,
    per_sample_zscore,
    run_target_origin_audit,
)


def _write_gz_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(text)


def _create_mock_10x_tarball(
    tar_path: Path,
    sample_dir: str,
    genes: list[str],
    barcodes: list[str],
    counts_mat: np.ndarray,
    *,
    include_macos_junk: bool = True,
) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        def _add_bytes(arcname: str, data: bytes) -> None:
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        if include_macos_junk:
            _add_bytes(f"{sample_dir}/._features.tsv.gz", b"\x00\x05\x16\x07junk")
            _add_bytes(f"{sample_dir}/.DS_Store", b"junk")

        feat_lines = "\n".join(f"ENSG{i:06d}\t{g}\tGene Expression" for i, g in enumerate(genes)) + "\n"
        feat_buf = io.BytesIO()
        with gzip.GzipFile(fileobj=feat_buf, mode="wb") as gz:
            gz.write(feat_lines.encode("utf-8"))
        _add_bytes(f"{sample_dir}/features.tsv.gz", feat_buf.getvalue())

        bc_lines = "\n".join(barcodes) + "\n"
        bc_buf = io.BytesIO()
        with gzip.GzipFile(fileobj=bc_buf, mode="wb") as gz:
            gz.write(bc_lines.encode("utf-8"))
        _add_bytes(f"{sample_dir}/barcodes.tsv.gz", bc_buf.getvalue())

        mtx_raw = io.BytesIO()
        mmwrite(mtx_raw, sparse.coo_matrix(counts_mat))
        mtx_buf = io.BytesIO()
        with gzip.GzipFile(fileobj=mtx_buf, mode="wb") as gz:
            gz.write(mtx_raw.getvalue())
        _add_bytes(f"{sample_dir}/matrix.mtx.gz", mtx_buf.getvalue())


def test_patient_id_collapses_matched_specimens() -> None:
    assert _canonical_patient_id_gse131309("SyS11") == "SyS11"
    assert _canonical_patient_id_gse131309("SyS11.met") == "SyS11"
    assert _canonical_patient_id_gse131309("SyS12") == "SyS12"
    assert _canonical_patient_id_gse131309("SyS12pt") == "SyS12"
    assert _canonical_patient_id_gse131309("SyS7") == "SyS7"


def test_pseudobulk_prevents_cell_pseudoreplication(tmp_path: Path) -> None:
    # 2 patients, each with 10 Malignant and 10 Macrophage cells (40 cells total)
    # Plus patient SyS11.met sharing patient_id with SyS11, and SyS10 with only 3 Macrophage cells (<5 dropped)
    rows = []
    cell_cols = []
    for p, sp, n_mal, n_mac in [
        ("SyS1", "SyS1", 10, 10),
        ("SyS2", "SyS2", 10, 10),
        ("SyS11", "SyS11", 6, 6),
        ("SyS11", "SyS11.met", 6, 6),
        ("SyS10", "SyS10", 10, 3),  # Macrophage < 5 should be dropped
    ]:
        for i in range(n_mal):
            cid = f"{sp}_M_{i}"
            cell_cols.append(cid)
            rows.append((cid, sp, "Malignant"))
        for i in range(n_mac):
            cid = f"{sp}_C_{i}"
            cell_cols.append(cid)
            rows.append((cid, sp, "Macrophage"))

    ann_df = pd.DataFrame(rows, columns=["title", "characteristics: sample", "characteristics: cell.type"])
    ann_path = tmp_path / "ann.csv.gz"
    ann_df.to_csv(ann_path, index=False, compression="gzip")

    # Genes: GPX4 higher in Malignant (50 vs 5), CD68 higher in Macrophage, PVRL3 alias -> NECTIN3
    # Include SLA to verify it is NOT mapped to SEPSECS
    gpx4 = [50 if "_M_" in c else 5 for c in cell_cols]
    cd68 = [1 if "_M_" in c else 40 for c in cell_cols]
    pvrl3 = [20 if "_M_" in c else 2 for c in cell_cols]
    sepsecs = [15 if "_M_" in c else 3 for c in cell_cols]
    sla = [0 if "_M_" in c else 99 for c in cell_cols]
    hk = [100] * len(cell_cols)

    lines = ["," + ",".join(cell_cols)]
    for g, vals in [("GPX4", gpx4), ("CD68", cd68), ("PVRL3", pvrl3), ("SEPSECS", sepsecs), ("SLA", sla), ("GAPDH", hk)]:
        lines.append(g + "," + ",".join(str(v) for v in vals))
    cnt_path = tmp_path / "cnt.csv.gz"
    _write_gz_text(cnt_path, "\n".join(lines) + "\n")

    cohort = load_gse131309_cohort(
        ann_path,
        cnt_path,
        cohort_name="GSE131309_MOCK",
        platform="Smart-seq2",
        sorting_protocol="CD45_FACS_sorted",
        min_cells_per_group=5,
        min_tme_strip_cells=5,
    )
    assert cohort.annotation_source == "author_annotated"
    # SyS10 Macrophage (n=3) dropped
    assert any(d["patient_id"] == "SyS10" and d["cell_type"] == "Macrophage" for d in cohort.dropped_groups)
    # SyS11 and SyS11.met collapsed to single patient SyS11 (12 cells each)
    assert cohort.patient_ct_ncells[("SyS11", "Malignant")] == 12
    assert cohort.patient_ct_ncells[("SyS11", "Macrophage")] == 12
    assert "NECTIN3" in cohort.gene_names
    assert "PVRL3" not in cohort.gene_names

    expr_df = build_compartment_expression_table([cohort], ["GPX4", "NECTIN3", "SEPSECS"])
    origin_df = run_target_origin_audit(expr_df)

    # Strictly 3 paired patients (SyS1, SyS2, SyS11) — NOT 4 specimens and NOT 79 cells!
    gpx4_row = origin_df[(origin_df["gene"] == "GPX4") & (origin_df["contrast"] == "Malignant_vs_Macrophage")].iloc[0]
    assert gpx4_row["n_patients_paired"] == 3
    assert gpx4_row["mean_diff_mal_minus_tme"] > 1.0
    assert gpx4_row["annotation_source"] == "author_annotated"
    # SEPSECS must NOT have been merged with SLA (99 in Macrophage)
    sep_row = origin_df[(origin_df["gene"] == "SEPSECS") & (origin_df["contrast"] == "Malignant_vs_Macrophage")].iloc[0]
    assert sep_row["mean_diff_mal_minus_tme"] > 0.5


def test_gse152048_loader_skips_macos_junk_and_labels_marker_inferred(tmp_path: Path) -> None:
    all_markers = sorted({g for gs in OS_LINEAGE_MARKERS.values() for g in gs})
    genes = all_markers + ["GPX4", "ADAM12"] + [f"BG{i}" for i in range(210)]
    n_genes = len(genes)
    # 6 osteoblastic cells, 6 macrophage cells, 2 low-quality cells (<200 detected genes)
    n_cells = 14
    mat = np.zeros((n_genes, n_cells), dtype=np.int32)
    gidx = {g: i for i, g in enumerate(genes)}
    for c in range(12):
        # Set 205 background genes to 1 so QC passes (>=200 genes, >=200 counts)
        for i in range(205):
            mat[gidx[f"BG{i}"], c] = 2
        if c < 6:
            for g in OS_LINEAGE_MARKERS["Malignant"]:
                mat[gidx[g], c] = 50
            mat[gidx["GPX4"], c] = 20
        else:
            for g in OS_LINEAGE_MARKERS["Macrophage"]:
                mat[gidx[g], c] = 50
            mat[gidx["GPX4"], c] = 5
    # Low quality cells (only 5 genes)
    mat[:5, 12:] = 1

    tar_path = tmp_path / "GSE152048_BC2.matrix.tar.gz"
    _create_mock_10x_tarball(
        tar_path,
        "BC2",
        genes,
        [f"BARCODE{i}-1" for i in range(n_cells)],
        mat,
        include_macos_junk=True,
    )
    cohort = load_gse152048_cohort(
        {"BC2": tar_path},
        min_genes_per_cell=200,
        min_counts_per_cell=200,
        min_cells_per_group=5,
    )
    assert cohort.annotation_source == "marker_inferred"
    assert cohort.qc_summary["n_cells_raw"] == 14
    assert cohort.qc_summary["n_cells_qc_kept"] == 12
    assert cohort.patient_ct_ncells[("BC2", "Malignant")] == 6
    assert cohort.patient_ct_ncells[("BC2", "Macrophage")] == 6

    expr_df = build_compartment_expression_table([cohort], ["GPX4", "ADAM12"])
    assert (expr_df["annotation_source"] == "marker_inferred").all()


def test_paired_wilcoxon_and_bh_fdr_edge_cases() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    stat, pval = _paired_wilcoxon(x, y)
    assert stat == 0.0
    assert math.isclose(pval, 2.0 / 64.0, rel_tol=1e-6)

    # Identical vectors -> p=1.0
    stat0, p0 = _paired_wilcoxon(x, x)
    assert stat0 == 0.0
    assert p0 == 1.0

    # Too few samples -> NaN
    _, p1 = _paired_wilcoxon(np.array([1.0]), np.array([0.0]))
    assert math.isnan(p1)

    q = _apply_bh_fdr([0.01, float("nan"), 0.05])
    assert math.isfinite(q[0]) and math.isnan(q[1]) and math.isfinite(q[2])


def test_stateless_zscore_logreg_separates_ss_and_tme_shift() -> None:
    rng = np.random.default_rng(7)
    genes = [f"G{i}" for i in range(30)]
    # 3 classes with clear signatures
    X_ss = rng.normal(0.0, 0.5, size=(15, 30))
    X_ss[:, :10] += 3.0
    X_lms = rng.normal(0.0, 0.5, size=(20, 30))
    X_lms[:, 10:20] += 3.0
    X_os = rng.normal(0.0, 0.5, size=(20, 30))
    X_os[:, 20:30] += 3.0

    train_X = pd.DataFrame(np.vstack([X_ss, X_lms, X_os]), columns=genes)
    train_y = ["SS"] * 15 + ["LMS"] * 20 + ["OS"] * 20
    clf = StatelessZScoreLogReg(c_reg=0.1).fit(train_X, train_y)

    # Pure SS sample vs TME-diluted SS sample (mixed 50/50 with LMS-like TME)
    mal_ss = pd.DataFrame(rng.normal(0.0, 0.3, size=(5, 30)), columns=genes)
    mal_ss.iloc[:, :10] += 3.0
    full_mix = mal_ss.copy()
    full_mix.iloc[:, 10:20] += 2.5

    m_mal = clf.predict_metrics(mal_ss, target_class="SS")
    m_full = clf.predict_metrics(full_mix, target_class="SS")
    assert (m_mal["p_SS"] > m_full["p_SS"]).all()
    assert (m_mal["centroid_cosine_dist_SS"] < m_full["centroid_cosine_dist_SS"]).all()


def test_per_sample_zscore_and_cp10k_and_strict_json(tmp_path: Path) -> None:
    # Monotonic affine transform leaves per-sample z-score invariant
    X = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]])
    Z1 = per_sample_zscore(X)
    Z2 = per_sample_zscore(X * 7.5 + 100.0)
    assert np.allclose(Z1[0], Z2[0])
    assert np.allclose(Z1[1], 0.0)

    # Zero-total pseudo-bulk safe
    assert np.all(_compute_log2_cp10k(np.zeros(4)) == 0.0)
    assert np.isclose(_compute_log2_cp10k(np.array([500.0, 500.0]))[0], np.log2(5001.0))

    out_json = tmp_path / "strict.json"
    _write_strict_json(out_json, {"ok": 1.0, "nan_val": float("nan"), "inf_val": float("inf"), "arr": np.array([1]).tolist()})
    parsed = json.loads(
        out_json.read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 token: {c}")),
    )
    assert parsed["nan_val"] is None
    assert parsed["inf_val"] is None
    assert parsed["ok"] == 1.0
