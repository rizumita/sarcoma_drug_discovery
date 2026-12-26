"""Item 3: Public scRNA-seq Malignant-vs-TME dissection and TME-stripping domain-shift test.

Cohorts:
- Primary: GSE131309 (Jerby-Arnon et al., Nature Medicine 2021) — Synovial Sarcoma
  - GSM3770931: Smart-seq2 (CD45-/CD45+ sorted), author_annotated
  - GSM3770932: 10x 3' (unsorted), author_annotated
- Secondary: GSE152048 (Zhou et al., Nature Communications 2020) — Osteosarcoma
  - 10x 3' primary samples (BC2, BC3, BC16, BC21), marker_inferred

Strict statistical hygiene:
- All compartment comparisons are aggregated at patient x cell_type pseudo-bulk level
  (raw counts summed, then log2(CP10K + 1); zero cell-level pseudoreplication).
- Paired Wilcoxon signed-rank tests across patients having both compartments.
- BH-FDR adjustment within each cohort across all tested (gene, contrast) pairs.
- TME-stripping domain-shift classifier is fit strictly on TCGA-SARC + TARGET-OS
  bulk RNA-seq with stateless per-sample z-score normalization (zero scRNA exposure).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.io import mmread
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.config import PipelineConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Canonical Definitions
# ---------------------------------------------------------------------------

FERROPTOSIS_SELENO_GENES: tuple[str, ...] = (
    "GPX4",
    "PSTK",
    "SEPSECS",
    "FXN",
    "TXNRD1",
    "AIFM2",
    "SLC7A11",
)

SURFACEOME_BENCHMARK_GENES: tuple[str, ...] = (
    "ADAM12",
    "LRRC15",
    "FAP",
    "CD248",
    "CD276",
    "PRAME",
    "FZD10",
    "CD70",
    "NECTIN3",
    "OPN3",
    "ULBP2",
    "SLCO5A1",
    "GPC3",
    "ROR1",
    "ROR2",
    "CSPG4",
    "MCAM",
    "B4GALNT1",
    "FGFR4",
)

ALL_TARGET_GENES: tuple[str, ...] = FERROPTOSIS_SELENO_GENES + SURFACEOME_BENCHMARK_GENES

GENE_GROUP_MAP: dict[str, str] = {
    **{g: "ferroptosis_seleno" for g in FERROPTOSIS_SELENO_GENES},
    **{g: "surfaceome_benchmark" for g in SURFACEOME_BENCHMARK_GENES},
}

# Verified unambiguous aliases only. Do NOT alias SLA -> SEPSECS (SLA is Src-like adaptor).
TARGET_GENE_ALIASES: dict[str, str] = {
    "PVRL3": "NECTIN3",
    "AMID": "AIFM2",
    "FSP1": "AIFM2",
}

GSE131309_CELL_TYPE_MAP: dict[str, str] = {
    "Malignant": "Malignant",
    "Fibroblast": "CAF",
    "Macrophage": "Macrophage",
    "T.CD8": "T_NK",
    "T.CD4": "T_NK",
    "T.cell": "T_NK",
    "NK": "T_NK",
    "Endothelial": "Endothelial",
    "B.cell": "B_cell",
    "Mastocyte": "Mastocyte",
}

# Canonical lineage marker modules for marker-inferred annotation of GSE152048 OS 10x
OS_LINEAGE_MARKERS: dict[str, tuple[str, ...]] = {
    "Malignant": ("RUNX2", "ALPL", "COL1A1", "IBSP"),
    "Macrophage": ("CD68", "C1QA", "LYZ", "TYROBP"),
    "T_NK": ("CD3D", "CD3E", "NKG7"),
    "CAF": ("DCN", "LUM", "ACTA2", "FAP"),
    "Endothelial": ("PECAM1", "VWF", "CLDN5"),
}

TME_CONTRASTS: tuple[str, ...] = ("CAF", "Macrophage", "T_NK", "Endothelial")

# Primary TCGA-SARC subtype mapping matching sarcoma_rna_classifier read-only
TCGA_SUBTYPE_MAP: dict[str, str] = {
    "leiomyosarcoma": "LMS",
    "dedifferentiated liposarcoma": "DDLPS",
    "undifferentiated pleomorphic sarcoma/malignant fibrous histiocytoma/high-grade spindle cell sarcoma": "UPS",
    "myxofibrosarcoma": "MFS",
    "synovial sarcoma": "SS",
    "malignant peripheral nerve sheath tumor": "MPNST",
}

TCGA_EXCLUDED_SUBTYPES: set[str] = {
    "desmoid/aggressive fibromatosis",
}

DEFAULT_OS_SAMPLES: tuple[str, ...] = ("BC2", "BC3", "BC16", "BC21")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_for_json(obj: Any) -> Any:
    """Convert NaN/Inf/numpy scalars cleanly for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_strict_json(path: Path, payload: Mapping[str, Any]) -> None:
    clean = _sanitize_for_json(dict(payload))
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _canonical_patient_id_gse131309(specimen_id: str) -> str:
    """Collapse matched multi-lesion / post-treatment specimen IDs to patient ID.

    In Jerby-Arnon GSE131309:
    - SyS11 and SyS11.met originate from patient SyS11
    - SyS12 and SyS12pt originate from patient SyS12
    """
    s = str(specimen_id).strip()
    if s.endswith(".met"):
        return s[:-4]
    if s.endswith("pt"):
        return s[:-2]
    return s


def _is_primary_specimen_gse131309(specimen_id: str) -> bool:
    s = str(specimen_id).strip()
    return not (s.endswith(".met") or s.endswith("pt"))


def _canonicalize_gene_symbol(symbol: str, alias_map: Mapping[str, str]) -> str:
    sym = str(symbol).strip().strip('"')
    return alias_map.get(sym, sym)


def _compute_log2_cp10k(counts: np.ndarray) -> np.ndarray:
    """Compute log2(CP10K + 1) along columns (each row = sample/pseudo-bulk)."""
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim == 1:
        total = float(np.sum(arr))
        if total <= 0.0 or not math.isfinite(total):
            return np.zeros_like(arr, dtype=np.float64)
        return np.log2(np.maximum(arr, 0.0) / total * 1e4 + 1.0)
    totals = np.sum(arr, axis=1, keepdims=True)
    safe_totals = np.where(totals > 0.0, totals, 1.0)
    cp10k = np.where(totals > 0.0, np.maximum(arr, 0.0) / safe_totals * 1e4, 0.0)
    return np.log2(cp10k + 1.0)


def _sparse_log2_cp10k(mat_genes_x_cells: sparse.csc_matrix) -> sparse.csc_matrix:
    """Compute cell-wise log2(CP10K + 1) on a genes x cells sparse matrix."""
    csc = mat_genes_x_cells.tocsc().astype(np.float64, copy=True)
    col_sums = np.asarray(csc.sum(axis=0)).ravel()
    safe_sums = np.where(col_sums > 0.0, col_sums, 1.0)
    inv_scale = np.where(col_sums > 0.0, 1e4 / safe_sums, 0.0)
    # Multiply each column j by inv_scale[j]
    col_idx = np.repeat(np.arange(csc.shape[1]), np.diff(csc.indptr))
    csc.data = np.log2(np.maximum(csc.data, 0.0) * inv_scale[col_idx] + 1.0)
    return csc


def _paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test handling small n / zero diffs."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    finite = np.isfinite(diff)
    diff = diff[finite]
    if diff.size < 2:
        return float("nan"), float("nan")
    if np.all(diff == 0.0):
        return 0.0, 1.0
    res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    if not math.isfinite(pval):
        return stat, float("nan")
    return stat, pval


def _min_possible_wilcoxon_p(n_paired: int) -> float | None:
    """Smallest achievable two-sided exact Wilcoxon signed-rank p-value for n pairs."""
    if n_paired < 1:
        return None
    return float(min(1.0, 2.0 / (2.0**n_paired)))


def _apply_bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if valid.any():
        _, qvals, _, _ = multipletests(arr[valid], method="fdr_bh")
        out[valid] = qvals
    return out


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CohortPseudoBulk:
    """Aggregated patient x cell_type raw counts and detection counts."""

    cohort: str
    disease: str
    platform: str
    annotation_source: str  # "author_annotated" or "marker_inferred"
    sorting_protocol: str
    gene_names: list[str]
    # Keyed by (patient_id, cell_type) -> (n_cells, sum_raw_counts, det_counts)
    patient_ct_counts: dict[tuple[str, str], np.ndarray]
    patient_ct_det: dict[tuple[str, str], np.ndarray]
    patient_ct_ncells: dict[tuple[str, str], int]
    dropped_groups: list[dict[str, Any]]
    # Specimen-level Full-Tumor vs Malignant-Only for TME-stripping
    specimen_tme_pairs: list[dict[str, Any]]
    qc_summary: dict[str, Any]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def _sum_duplicate_genes(df_counts: pd.DataFrame, alias_map: Mapping[str, str]) -> pd.DataFrame:
    """Map unambiguous aliases and sum raw counts for duplicate gene symbols."""
    mapped = [_canonicalize_gene_symbol(g, alias_map) for g in df_counts.index]
    df_counts = df_counts.copy()
    df_counts.index = mapped
    if df_counts.index.duplicated().any():
        df_counts = df_counts.groupby(level=0, sort=False).sum()
    return df_counts


def load_gse131309_cohort(
    annotations_path: Path,
    counts_path: Path,
    *,
    cohort_name: str,
    platform: str,
    sorting_protocol: str,
    min_cells_per_group: int = 5,
    min_tme_strip_cells: int = 10,
    alias_map: Mapping[str, str] = TARGET_GENE_ALIASES,
) -> CohortPseudoBulk:
    """Load one GSE131309 matrix (Smart-seq2 or 10x) into patient x cell_type pseudo-bulk."""
    ann = pd.read_csv(annotations_path)
    title_col = "title"
    sample_col = "characteristics: sample"
    ct_col = "characteristics: cell.type"
    for col in (title_col, sample_col, ct_col):
        if col not in ann.columns:
            raise ValueError(f"Missing column {col!r} in {annotations_path}")

    ann = ann[[title_col, sample_col, ct_col]].copy()
    ann["cell_id"] = ann[title_col].astype(str).str.strip()
    ann["specimen_id"] = ann[sample_col].astype(str).str.strip()
    ann["patient_id"] = ann["specimen_id"].map(_canonical_patient_id_gse131309)
    ann["cell_type_raw"] = ann[ct_col].astype(str).str.strip()
    ann["cell_type"] = ann["cell_type_raw"].map(GSE131309_CELL_TYPE_MAP).fillna(ann["cell_type_raw"])

    # Stream CSV rows into numpy float64 matrix to avoid massive pandas overhead
    with gzip.open(counts_path, "rt", encoding="utf-8") as fh:
        header_line = fh.readline().rstrip("\n\r")
        raw_cols = [c.strip().strip('"') for c in header_line.split(",")]
        cell_cols = raw_cols[1:]
        ann_indexed = ann.set_index("cell_id")
        common_mask = np.array([c in ann_indexed.index for c in cell_cols], dtype=bool)
        keep_cells = [c for c, m in zip(cell_cols, common_mask) if m]
        if not keep_cells:
            raise ValueError(f"No overlapping cell IDs between {annotations_path} and {counts_path}")
        meta = ann_indexed.loc[keep_cells].reset_index()

        # Precompute group indices for fast vectorized aggregation per gene row
        patient_ct_keys: list[tuple[str, str]] = sorted(
            set(zip(meta["patient_id"].tolist(), meta["cell_type"].tolist()))
        )
        key_to_idx = {k: i for i, k in enumerate(patient_ct_keys)}
        cell_group_idx = np.array(
            [key_to_idx[(p, ct)] for p, ct in zip(meta["patient_id"], meta["cell_type"])],
            dtype=np.int32,
        )
        n_groups = len(patient_ct_keys)
        group_ncells = np.bincount(cell_group_idx, minlength=n_groups).astype(int)

        # Specimen-level Full vs Malignant indices
        specimens = sorted(meta["specimen_id"].unique().tolist())
        spec_mal_mask: dict[str, np.ndarray] = {}
        spec_tme_mask: dict[str, np.ndarray] = {}
        for sp in specimens:
            sp_m = (meta["specimen_id"].to_numpy() == sp)
            ct_arr = meta["cell_type"].to_numpy()
            spec_mal_mask[sp] = sp_m & (ct_arr == "Malignant")
            spec_tme_mask[sp] = sp_m & (ct_arr != "Malignant")
        qualifying_specs = [
            sp
            for sp in specimens
            if int(spec_mal_mask[sp].sum()) >= min_tme_strip_cells
            and int(spec_tme_mask[sp].sum()) >= min_tme_strip_cells
        ]
        # Map cell -> qualifying specimen malignant (0..2S-1) or tme (S..2S-1)
        n_q = len(qualifying_specs)
        spec_group_idx = np.full(len(keep_cells), -1, dtype=np.int32)
        for s_idx, sp in enumerate(qualifying_specs):
            spec_group_idx[spec_mal_mask[sp]] = 2 * s_idx
            spec_group_idx[spec_tme_mask[sp]] = 2 * s_idx + 1

        keep_indices = np.flatnonzero(common_mask)
        n_keep = len(keep_indices)
        all_keep = bool(n_keep == len(cell_cols))

        gene_to_sum: dict[str, np.ndarray] = {}
        gene_to_det: dict[str, np.ndarray] = {}
        gene_to_spec: dict[str, np.ndarray] = {}
        n_raw_genes = 0

        for line in fh:
            line = line.rstrip("\n\r")
            if not line:
                continue
            first_comma = line.find(",")
            if first_comma < 0:
                continue
            raw_gene = line[:first_comma].strip().strip('"')
            canon_gene = _canonicalize_gene_symbol(raw_gene, alias_map)
            vals = np.fromstring(line[first_comma + 1 :], sep=",", dtype=np.float64)
            if vals.size != len(cell_cols):
                raise ValueError(
                    f"Row {raw_gene!r} in {counts_path} has {vals.size} cols, expected {len(cell_cols)}"
                )
            if not all_keep:
                vals = vals[keep_indices]
            vals = np.maximum(vals, 0.0)
            n_raw_genes += 1

            g_sum = np.bincount(cell_group_idx, weights=vals, minlength=n_groups)
            g_det = np.bincount(cell_group_idx, weights=(vals > 0.0).astype(np.float64), minlength=n_groups)
            if canon_gene in gene_to_sum:
                gene_to_sum[canon_gene] += g_sum
                gene_to_det[canon_gene] = np.minimum(
                    gene_to_det[canon_gene] + g_det, group_ncells.astype(np.float64)
                )
            else:
                gene_to_sum[canon_gene] = g_sum
                gene_to_det[canon_gene] = g_det

            if n_q > 0:
                valid_s = spec_group_idx >= 0
                s_sum = np.bincount(
                    spec_group_idx[valid_s],
                    weights=vals[valid_s],
                    minlength=2 * n_q,
                )
                if canon_gene in gene_to_spec:
                    gene_to_spec[canon_gene] += s_sum
                else:
                    gene_to_spec[canon_gene] = s_sum

    gene_names = sorted(gene_to_sum.keys())
    sum_mat = np.vstack([gene_to_sum[g] for g in gene_names])  # (G, n_groups)
    det_mat = np.vstack([gene_to_det[g] for g in gene_names])  # (G, n_groups)

    patient_ct_counts: dict[tuple[str, str], np.ndarray] = {}
    patient_ct_det: dict[tuple[str, str], np.ndarray] = {}
    patient_ct_ncells: dict[tuple[str, str], int] = {}
    dropped_groups: list[dict[str, Any]] = []

    for gi, key in enumerate(patient_ct_keys):
        nc = int(group_ncells[gi])
        if nc < min_cells_per_group:
            dropped_groups.append(
                {
                    "cohort": cohort_name,
                    "patient_id": key[0],
                    "cell_type": key[1],
                    "n_cells": nc,
                    "reason": f"n_cells<{min_cells_per_group}",
                }
            )
            continue
        patient_ct_counts[key] = sum_mat[:, gi]
        patient_ct_det[key] = det_mat[:, gi]
        patient_ct_ncells[key] = nc

    specimen_tme_pairs: list[dict[str, Any]] = []
    if n_q > 0:
        spec_mat = np.vstack([gene_to_spec[g] for g in gene_names])  # (G, 2*n_q)
        for s_idx, sp in enumerate(qualifying_specs):
            mal_vec = spec_mat[:, 2 * s_idx]
            tme_vec = spec_mat[:, 2 * s_idx + 1]
            full_vec = mal_vec + tme_vec
            n_mal = int(spec_mal_mask[sp].sum())
            n_tme = int(spec_tme_mask[sp].sum())
            specimen_tme_pairs.append(
                {
                    "cohort": cohort_name,
                    "platform": platform,
                    "sorting_protocol": sorting_protocol,
                    "specimen_id": sp,
                    "patient_id": _canonical_patient_id_gse131309(sp),
                    "is_primary_patient_rep": _is_primary_specimen_gse131309(sp),
                    "n_malignant_cells": n_mal,
                    "n_tme_cells": n_tme,
                    "n_total_cells": n_mal + n_tme,
                    "tme_fraction": float(n_tme / (n_mal + n_tme)),
                    "gene_names": gene_names,
                    "full_counts": full_vec,
                    "malignant_counts": mal_vec,
                }
            )

    qc_summary = {
        "cohort": cohort_name,
        "platform": platform,
        "sorting_protocol": sorting_protocol,
        "annotation_source": "author_annotated",
        "n_cells_annotated": int(len(ann)),
        "n_cells_matched": int(len(keep_cells)),
        "n_raw_genes": int(n_raw_genes),
        "n_unique_genes": int(len(gene_names)),
        "n_specimens": int(len(specimens)),
        "n_unique_patients": int(meta["patient_id"].nunique()),
        "n_kept_patient_ct_groups": int(len(patient_ct_counts)),
        "n_dropped_patient_ct_groups": int(len(dropped_groups)),
        "n_tme_strip_specimens": int(len(specimen_tme_pairs)),
        "cell_type_counts": {k: int(v) for k, v in meta["cell_type"].value_counts().sort_index().items()},
        "patient_cell_counts": {k: int(v) for k, v in meta["patient_id"].value_counts().sort_index().items()},
    }

    return CohortPseudoBulk(
        cohort=cohort_name,
        disease="Synovial Sarcoma",
        platform=platform,
        annotation_source="author_annotated",
        sorting_protocol=sorting_protocol,
        gene_names=gene_names,
        patient_ct_counts=patient_ct_counts,
        patient_ct_det=patient_ct_det,
        patient_ct_ncells=patient_ct_ncells,
        dropped_groups=dropped_groups,
        specimen_tme_pairs=specimen_tme_pairs,
        qc_summary=qc_summary,
    )


def _read_10x_tarball(
    tar_path: Path,
    alias_map: Mapping[str, str] = TARGET_GENE_ALIASES,
) -> tuple[list[str], list[str], sparse.csc_matrix]:
    """Read a 10x CellRanger matrix tarball, skipping macOS ._ resource forks."""
    features_member = None
    barcodes_member = None
    matrix_member = None
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in sorted(tf.getmembers(), key=lambda x: x.name):
            base = Path(m.name).name
            if not m.isfile() or base.startswith("._") or base == ".DS_Store":
                continue
            if base in {"features.tsv.gz", "genes.tsv.gz", "features.tsv", "genes.tsv"}:
                features_member = m
            elif base in {"barcodes.tsv.gz", "barcodes.tsv"}:
                barcodes_member = m
            elif base in {"matrix.mtx.gz", "matrix.mtx"}:
                matrix_member = m
        if features_member is None or barcodes_member is None or matrix_member is None:
            raise FileNotFoundError(f"Incomplete 10x matrix archive: {tar_path}")

        def _extract_bytes(member: tarfile.TarInfo) -> bytes:
            raw = tf.extractfile(member)
            if raw is None:
                raise ValueError(f"Failed extracting {member.name} from {tar_path}")
            return raw.read()

        feat_bytes = _extract_bytes(features_member)
        bc_bytes = _extract_bytes(barcodes_member)
        mtx_bytes = _extract_bytes(matrix_member)

    def _open_text(buf: bytes, name: str) -> io.TextIOWrapper:
        bio = io.BytesIO(buf)
        if name.endswith(".gz"):
            return io.TextIOWrapper(gzip.GzipFile(fileobj=bio), encoding="utf-8")
        return io.TextIOWrapper(bio, encoding="utf-8")

    raw_genes: list[str] = []
    with _open_text(feat_bytes, features_member.name) as fh:
        for line in fh:
            parts = line.rstrip("\n\r").split("\t")
            sym = parts[1] if len(parts) >= 2 else parts[0]
            raw_genes.append(_canonicalize_gene_symbol(sym, alias_map))

    barcodes: list[str] = []
    with _open_text(bc_bytes, barcodes_member.name) as fh:
        for line in fh:
            bc = line.strip()
            if bc:
                barcodes.append(bc)

    bio_mtx = io.BytesIO(mtx_bytes)
    if matrix_member.name.endswith(".gz"):
        with gzip.GzipFile(fileobj=bio_mtx) as gz:
            mat = mmread(gz, spmatrix=True).tocsc()
    else:
        mat = mmread(bio_mtx, spmatrix=True).tocsc()

    if mat.shape != (len(raw_genes), len(barcodes)):
        raise ValueError(
            f"10x shape mismatch in {tar_path}: matrix={mat.shape}, genes={len(raw_genes)}, barcodes={len(barcodes)}"
        )

    # Collapse duplicate gene symbols by summing raw counts
    unique_genes = sorted(set(raw_genes))
    if len(unique_genes) < len(raw_genes):
        g_to_idx = {g: i for i, g in enumerate(unique_genes)}
        row_map = np.array([g_to_idx[g] for g in raw_genes], dtype=np.int32)
        collapse = sparse.csr_matrix(
            (np.ones(len(raw_genes), dtype=np.float64), (row_map, np.arange(len(raw_genes)))),
            shape=(len(unique_genes), len(raw_genes)),
        )
        mat = (collapse @ mat).tocsc()
        return unique_genes, barcodes, mat
    return raw_genes, barcodes, mat


def score_and_classify_marker_cells(
    gene_names: Sequence[str],
    log2_cp10k_genes_x_cells: sparse.csc_matrix,
    *,
    marker_modules: Mapping[str, Sequence[str]] = OS_LINEAGE_MARKERS,
    min_score: float = 0.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Assign major cell compartments using within-sample z-scored canonical marker module scores.

    Using per-gene z-scores prevents overwhelmingly abundant genes (e.g., COL1A1) from
    dominating module scores across unrelated mesenchymal lineages. Cells with all module
    scores <= min_score are labeled "Unassigned".
    """
    g_to_row = {g: i for i, g in enumerate(gene_names)}
    csr = log2_cp10k_genes_x_cells.tocsr()
    n_cells = csr.shape[1]
    labels = list(marker_modules.keys())
    score_mat = np.full((len(labels), n_cells), np.nan, dtype=np.float64)
    scores_dict: dict[str, np.ndarray] = {}

    for li, ct in enumerate(labels):
        present_rows = [g_to_row[g] for g in marker_modules[ct] if g in g_to_row]
        if not present_rows:
            scores_dict[ct] = np.zeros(n_cells, dtype=np.float64)
            score_mat[li] = -np.inf
            continue
        sub = csr[present_rows, :].toarray().astype(np.float64)  # (k, n_cells)
        mu = sub.mean(axis=1, keepdims=True)
        sigma = sub.std(axis=1, keepdims=True)
        z = np.where(sigma > 1e-12, (sub - mu) / np.where(sigma > 1e-12, sigma, 1.0), 0.0)
        mod_score = z.mean(axis=0)
        score_mat[li] = mod_score
        scores_dict[ct] = mod_score

    best_idx = np.argmax(score_mat, axis=0)
    best_score = score_mat[best_idx, np.arange(n_cells)]
    assigned = np.array(
        [labels[i] if (math.isfinite(s) and s > min_score) else "Unassigned" for i, s in zip(best_idx, best_score)],
        dtype=object,
    )
    return assigned, scores_dict


def load_gse152048_cohort(
    sample_tarballs: Mapping[str, Path],
    *,
    cohort_name: str = "GSE152048_OS_10x",
    min_genes_per_cell: int = 200,
    min_counts_per_cell: int = 200,
    min_cells_per_group: int = 5,
    alias_map: Mapping[str, str] = TARGET_GENE_ALIASES,
) -> CohortPseudoBulk:
    """Load GSE152048 10x OS samples with QC filtering and marker-inferred annotations."""
    per_sample_data: dict[str, tuple[list[str], sparse.csc_matrix, np.ndarray]] = {}
    common_genes: set[str] | None = None
    total_cells_raw = 0
    total_cells_kept = 0
    sample_qc: dict[str, Any] = {}

    for sample_id in sorted(sample_tarballs.keys()):
        tar_path = sample_tarballs[sample_id]
        genes, barcodes, mat = _read_10x_tarball(tar_path, alias_map=alias_map)
        n_raw = mat.shape[1]
        total_cells_raw += n_raw

        n_genes_det = np.diff(mat.tocsc().indptr)
        n_counts = np.asarray(mat.sum(axis=0)).ravel()
        keep = (n_genes_det >= min_genes_per_cell) & (n_counts >= min_counts_per_cell)
        mat_qc = mat[:, keep].tocsc()
        n_kept = mat_qc.shape[1]
        total_cells_kept += n_kept

        log_mat = _sparse_log2_cp10k(mat_qc)
        assigned, _ = score_and_classify_marker_cells(genes, log_mat, marker_modules=OS_LINEAGE_MARKERS)

        per_sample_data[sample_id] = (genes, mat_qc, assigned)
        ct_counts = pd.Series(assigned).value_counts().sort_index().to_dict()
        sample_qc[sample_id] = {
            "n_cells_raw": int(n_raw),
            "n_cells_qc_kept": int(n_kept),
            "n_cells_dropped": int(n_raw - n_kept),
            "cell_type_counts": {str(k): int(v) for k, v in ct_counts.items()},
        }
        if common_genes is None:
            common_genes = set(genes)
        else:
            common_genes &= set(genes)

    assert common_genes is not None
    gene_names = sorted(common_genes)
    patient_ct_counts: dict[tuple[str, str], np.ndarray] = {}
    patient_ct_det: dict[tuple[str, str], np.ndarray] = {}
    patient_ct_ncells: dict[tuple[str, str], int] = {}
    dropped_groups: list[dict[str, Any]] = []
    agg_ct_totals: dict[str, int] = {}

    for sample_id in sorted(per_sample_data.keys()):
        genes, mat_qc, assigned = per_sample_data[sample_id]
        g_to_idx = {g: i for i, g in enumerate(genes)}
        row_sel = np.array([g_to_idx[g] for g in gene_names], dtype=np.int32)
        sub_all = mat_qc[row_sel, :].tocsc()

        for ct in sorted(set(assigned.tolist())):
            if ct == "Unassigned":
                agg_ct_totals[ct] = agg_ct_totals.get(ct, 0) + int((assigned == ct).sum())
                continue
            mask = assigned == ct
            nc = int(mask.sum())
            agg_ct_totals[ct] = agg_ct_totals.get(ct, 0) + nc
            key = (sample_id, ct)
            if nc < min_cells_per_group:
                dropped_groups.append(
                    {
                        "cohort": cohort_name,
                        "patient_id": sample_id,
                        "cell_type": ct,
                        "n_cells": nc,
                        "reason": f"n_cells<{min_cells_per_group}",
                    }
                )
                continue
            sub_ct = sub_all[:, mask]
            s_vec = np.asarray(sub_ct.sum(axis=1)).ravel().astype(np.float64)
            # Count cells with count > 0 per gene
            d_vec = np.asarray((sub_ct > 0).sum(axis=1)).ravel().astype(np.float64)
            patient_ct_counts[key] = s_vec
            patient_ct_det[key] = d_vec
            patient_ct_ncells[key] = nc

    qc_summary = {
        "cohort": cohort_name,
        "platform": "10x_3prime",
        "sorting_protocol": "unsorted",
        "annotation_source": "marker_inferred",
        "marker_modules": {k: list(v) for k, v in OS_LINEAGE_MARKERS.items()},
        "min_genes_per_cell": int(min_genes_per_cell),
        "min_counts_per_cell": int(min_counts_per_cell),
        "n_patients": int(len(sample_tarballs)),
        "n_cells_raw": int(total_cells_raw),
        "n_cells_qc_kept": int(total_cells_kept),
        "n_unique_genes": int(len(gene_names)),
        "n_kept_patient_ct_groups": int(len(patient_ct_counts)),
        "n_dropped_patient_ct_groups": int(len(dropped_groups)),
        "cell_type_counts": dict(sorted(agg_ct_totals.items())),
        "samples": sample_qc,
    }

    return CohortPseudoBulk(
        cohort=cohort_name,
        disease="Osteosarcoma",
        platform="10x_3prime",
        annotation_source="marker_inferred",
        sorting_protocol="unsorted",
        gene_names=gene_names,
        patient_ct_counts=patient_ct_counts,
        patient_ct_det=patient_ct_det,
        patient_ct_ncells=patient_ct_ncells,
        dropped_groups=dropped_groups,
        specimen_tme_pairs=[],
        qc_summary=qc_summary,
    )


# ---------------------------------------------------------------------------
# Pseudo-bulk tables & paired patient-level statistics
# ---------------------------------------------------------------------------


def build_compartment_expression_table(
    cohorts: Sequence[CohortPseudoBulk],
    target_genes: Sequence[str] = ALL_TARGET_GENES,
) -> pd.DataFrame:
    """Build patient x cell_type pseudo-bulk expression table for target genes."""
    rows: list[dict[str, Any]] = []
    for c in cohorts:
        g_to_idx = {g: i for i, g in enumerate(c.gene_names)}
        present_genes = [g for g in target_genes if g in g_to_idx]
        if not present_genes:
            continue
        for (patient_id, cell_type), raw_vec in sorted(c.patient_ct_counts.items()):
            det_vec = c.patient_ct_det[(patient_id, cell_type)]
            nc = c.patient_ct_ncells[(patient_id, cell_type)]
            pb_log2 = _compute_log2_cp10k(raw_vec)
            total_reads = float(np.sum(raw_vec))
            for g in present_genes:
                gi = g_to_idx[g]
                rows.append(
                    {
                        "cohort": c.cohort,
                        "disease": c.disease,
                        "platform": c.platform,
                        "annotation_source": c.annotation_source,
                        "patient_id": patient_id,
                        "cell_type": cell_type,
                        "n_cells": int(nc),
                        "total_counts_pseudo_bulk": total_reads,
                        "gene": g,
                        "gene_group": GENE_GROUP_MAP.get(g, "other"),
                        "raw_count_sum": float(raw_vec[gi]),
                        "pseudo_bulk_log2_cp10k": float(pb_log2[gi]),
                        "detection_rate_pct": float(100.0 * det_vec[gi] / nc) if nc > 0 else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def _classify_dominant_compartment(means_by_ct: Mapping[str, float]) -> str:
    if not means_by_ct:
        return "unmeasured"
    max_ct, max_val = max(means_by_ct.items(), key=lambda kv: kv[1])
    if max_val < 1.0:
        return "low_or_undetected"
    mal_val = means_by_ct.get("Malignant")
    # Compare highest compartment vs second highest
    sorted_vals = sorted(means_by_ct.items(), key=lambda kv: kv[1], reverse=True)
    if len(sorted_vals) >= 2:
        gap = sorted_vals[0][1] - sorted_vals[1][1]
        if gap < 0.75:
            if mal_val is not None and (max_val - mal_val) < 0.75:
                return "shared_malignant_and_tme"
            return "shared_tme"
    label_map = {
        "Malignant": "malignant_enriched",
        "CAF": "caf_enriched",
        "Macrophage": "macrophage_enriched",
        "T_NK": "tnk_enriched",
        "Endothelial": "endothelial_enriched",
    }
    return label_map.get(max_ct, f"{max_ct.lower()}_enriched")


def run_target_origin_audit(
    expr_df: pd.DataFrame,
    *,
    contrasts: Sequence[str] = TME_CONTRASTS,
) -> pd.DataFrame:
    """Paired patient-level Wilcoxon signed-rank tests (Malignant vs TME compartments).

    Never uses cells as replicates. BH-FDR is applied within each cohort across all
    tested (gene, contrast) pairs with finite p-values.
    """
    if expr_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for cohort, cdf in expr_df.groupby("cohort", sort=True):
        disease = str(cdf["disease"].iloc[0])
        platform = str(cdf["platform"].iloc[0])
        ann_src = str(cdf["annotation_source"].iloc[0])

        # Compute dominant compartment label per gene across core compartments
        core_cts = ("Malignant", *contrasts)
        dom_map: dict[str, str] = {}
        for gene, gdf in cdf.groupby("gene", sort=True):
            sub_core = gdf[gdf["cell_type"].isin(core_cts)]
            ct_means = sub_core.groupby("cell_type")["pseudo_bulk_log2_cp10k"].mean().to_dict()
            dom_map[str(gene)] = _classify_dominant_compartment(ct_means)

        cohort_rows: list[dict[str, Any]] = []
        for gene, gdf in cdf.groupby("gene", sort=True):
            gene_str = str(gene)
            gene_group = str(gdf["gene_group"].iloc[0])
            piv_expr = gdf.pivot(index="patient_id", columns="cell_type", values="pseudo_bulk_log2_cp10k")
            piv_det = gdf.pivot(index="patient_id", columns="cell_type", values="detection_rate_pct")
            piv_nc = gdf.pivot(index="patient_id", columns="cell_type", values="n_cells")

            for tme_ct in contrasts:
                if "Malignant" not in piv_expr.columns or tme_ct not in piv_expr.columns:
                    continue
                pair = piv_expr[["Malignant", tme_ct]].dropna()
                n_paired = int(len(pair))
                if n_paired == 0:
                    continue
                mal_vals = pair["Malignant"].to_numpy(dtype=np.float64)
                tme_vals = pair[tme_ct].to_numpy(dtype=np.float64)
                diffs = mal_vals - tme_vals

                det_pair = piv_det.loc[pair.index, ["Malignant", tme_ct]]
                nc_pair = piv_nc.loc[pair.index, ["Malignant", tme_ct]]
                stat, pval = _paired_wilcoxon(mal_vals, tme_vals)

                cohort_rows.append(
                    {
                        "cohort": str(cohort),
                        "disease": disease,
                        "platform": platform,
                        "annotation_source": ann_src,
                        "gene": gene_str,
                        "gene_group": gene_group,
                        "contrast": f"Malignant_vs_{tme_ct}",
                        "tme_compartment": tme_ct,
                        "n_patients_paired": n_paired,
                        "median_cells_malignant": float(np.median(nc_pair["Malignant"])),
                        "median_cells_tme": float(np.median(nc_pair[tme_ct])),
                        "mean_log2_cp10k_malignant": float(np.mean(mal_vals)),
                        "mean_log2_cp10k_tme": float(np.mean(tme_vals)),
                        "mean_diff_mal_minus_tme": float(np.mean(diffs)),
                        "median_diff_mal_minus_tme": float(np.median(diffs)),
                        "mean_det_pct_malignant": float(np.mean(det_pair["Malignant"])),
                        "mean_det_pct_tme": float(np.mean(det_pair[tme_ct])),
                        "n_patients_mal_higher": int(np.sum(diffs > 0.0)),
                        "wilcoxon_stat": stat,
                        "p_value": pval,
                        "min_possible_p": _min_possible_wilcoxon_p(n_paired),
                        "fdr_bh": float("nan"),
                        "dominant_compartment": dom_map.get(gene_str, "unmeasured"),
                    }
                )

        if cohort_rows:
            pvals = [r["p_value"] for r in cohort_rows]
            fdrs = _apply_bh_fdr(pvals)
            for r, q in zip(cohort_rows, fdrs):
                r["fdr_bh"] = float(q) if math.isfinite(q) else float("nan")
            rows.extend(cohort_rows)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["cohort", "gene_group", "gene", "contrast"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Stateless per-sample z-score L2 multinomial logistic regression & TME-stripping
# ---------------------------------------------------------------------------


def per_sample_zscore(X: np.ndarray) -> np.ndarray:
    """Stateless row-wise z-score normalization (mean 0, std 1 per sample)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(arr.shape[0]):
        row = arr[i]
        finite = np.isfinite(row)
        if not finite.any():
            out[i] = 0.0
            continue
        mu = float(np.mean(row[finite]))
        sigma = float(np.std(row[finite]))
        vals = np.where(finite, row, mu)
        out[i] = (vals - mu) / sigma if sigma > 1e-12 else 0.0
    return out


def _row_l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return X / norms


class StatelessZScoreLogReg:
    """Pure-scipy L2 multinomial logistic regression matching sarcoma_rna_classifier.

    Pipeline: stateless per-sample z-score -> training StandardScaler ->
    balanced-weight L2 multinomial logistic regression (C=0.1, lambda=1/C).
    Centroids are computed in stateless per-sample z-score space (L2-normalized).
    """

    def __init__(self, c_reg: float = 0.1) -> None:
        self.c_reg = float(c_reg)
        self.classes_: list[str] = []
        self.feature_names_: list[str] = []
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: Sequence[str]) -> "StatelessZScoreLogReg":
        self.feature_names_ = [str(c) for c in X.columns]
        X_arr = X.to_numpy(dtype=np.float64)
        y_arr = np.asarray(y, dtype=object)
        classes = sorted(set(y_arr.tolist()))
        k = len(classes)
        if k < 2:
            raise ValueError(f"Need >=2 classes to fit classifier, got {classes}")
        self.classes_ = classes
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([cls_to_idx[c] for c in y_arr], dtype=np.int64)

        X_z = per_sample_zscore(X_arr)
        # Class centroids strictly in per-sample z-score space
        centroids = np.vstack([X_z[y_idx == ci].mean(axis=0) for ci in range(k)])
        self.centroids_ = _row_l2_normalize(centroids)

        # StandardScaler on training fold only
        mu = X_z.mean(axis=0)
        sd = X_z.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        self.scaler_mean_ = mu
        self.scaler_scale_ = sd
        X_sc = (X_z - mu) / sd

        n, p = X_sc.shape
        counts = np.bincount(y_idx, minlength=k).astype(np.float64)
        cls_weights = n / (k * counts)
        sample_w = cls_weights[y_idx]  # (n,)

        y_onehot = np.zeros((n, k), dtype=np.float64)
        y_onehot[np.arange(n), y_idx] = 1.0
        reg_lambda = 1.0 / self.c_reg

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            W = params[: k * p].reshape(k, p)
            b = params[k * p :]
            logits = X_sc @ W.T + b  # (n, k)
            lse = logsumexp(logits, axis=1, keepdims=True)
            log_probs = logits - lse
            probs = np.exp(log_probs)
            nll = -np.sum(sample_w * log_probs[np.arange(n), y_idx])
            reg = 0.5 * reg_lambda * np.sum(W * W)
            diff = (probs - y_onehot) * sample_w[:, None]
            grad_W = diff.T @ X_sc + reg_lambda * W
            grad_b = diff.sum(axis=0)
            return float(nll + reg), np.concatenate([grad_W.ravel(), grad_b])

        x0 = np.zeros(k * p + k, dtype=np.float64)
        res = minimize(loss_and_grad, x0, method="L-BFGS-B", jac=True)
        if not res.success:
            logger.warning("L-BFGS-B did not strictly converge: %s", res.message)
        self.coef_ = res.x[: k * p].reshape(k, p)
        self.intercept_ = res.x[k * p :]
        return self

    def predict_metrics(
        self,
        X: pd.DataFrame,
        *,
        target_class: str = "SS",
        external_centroid_unit: np.ndarray | None = None,
    ) -> pd.DataFrame:
        assert self.scaler_mean_ is not None
        assert self.scaler_scale_ is not None
        assert self.coef_ is not None
        assert self.intercept_ is not None
        assert self.centroids_ is not None

        X_arr = X.loc[:, self.feature_names_].to_numpy(dtype=np.float64)
        X_z = per_sample_zscore(X_arr)
        X_unit = _row_l2_normalize(X_z)
        cos_sim = X_unit @ self.centroids_.T
        min_cos_dist = 1.0 - np.max(cos_sim, axis=1)

        if target_class in self.classes_:
            tc_idx = self.classes_.index(target_class)
            tc_cos_dist = 1.0 - cos_sim[:, tc_idx]
        else:
            tc_idx = -1
            tc_cos_dist = np.full(len(X), np.nan, dtype=np.float64)

        X_sc = (X_z - self.scaler_mean_) / self.scaler_scale_
        logits = X_sc @ self.coef_.T + self.intercept_
        probs = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        pred_idx = np.argmax(probs, axis=1)
        pred_labels = [self.classes_[i] for i in pred_idx]
        max_prob = np.max(probs, axis=1)
        p_target = probs[:, tc_idx] if tc_idx >= 0 else np.full(len(X), np.nan, dtype=np.float64)

        out = pd.DataFrame(
            {
                "pred_subtype": pred_labels,
                "max_prob": max_prob,
                f"p_{target_class}": p_target,
                "centroid_cosine_dist_min": min_cos_dist,
                f"centroid_cosine_dist_{target_class}": tc_cos_dist,
            },
            index=X.index,
        )
        if external_centroid_unit is not None:
            ext_u = _row_l2_normalize(external_centroid_unit.reshape(1, -1)).ravel()
            out["depmap_ss_centroid_cosine_dist"] = 1.0 - (X_unit @ ext_u)
        else:
            out["depmap_ss_centroid_cosine_dist"] = np.nan
        return out


def _load_panel_genes_and_aliases(panel_yaml: Path) -> tuple[list[str], dict[str, list[str]]]:
    raw = yaml.safe_load(panel_yaml.read_text(encoding="utf-8"))
    aliases_raw = raw.get("aliases", {}) or {}
    aliases = {str(k): [str(x) for x in v] for k, v in aliases_raw.items()}
    seen: set[str] = set()
    genes: list[str] = []
    for panel_info in (raw.get("panels", {}) or {}).values():
        for g in panel_info.get("genes", []) or []:
            gs = str(g)
            if gs not in seen:
                seen.add(gs)
                genes.append(gs)
    return genes, aliases


def _is_primary_bulk_sample(sample_type: str, sample_id: str) -> bool:
    st = str(sample_type).strip().lower()
    if st in {"primary", "primary solid tumor", "primary tumor", "primary blood derived cancer"}:
        return True
    if "normal" in st or "metast" in st or "recurrent" in st or "control" in st:
        return False
    parts = str(sample_id).split("-")
    if len(parts) >= 4:
        code = parts[3][:2]
        if code in {"01", "03"}:
            return True
        if code.isdigit() and int(code) >= 10:
            return False
    return st == ""


def _load_cbioportal_bulk_cohort(
    tar_path: Path,
    study_name: str,
    panel_genes: Sequence[str],
    aliases: Mapping[str, Sequence[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load TCGA-SARC or TARGET-OS primary tumor expression (samples x genes, log2(x+1))."""
    with tarfile.open(tar_path, "r:gz") as tf:
        members = sorted(tf.getmembers(), key=lambda x: x.name)
        sample_m = next(m for m in members if m.name.endswith("data_clinical_sample.txt"))
        expr_m = next(m for m in members if "data_mrna" in m.name and m.name.endswith(".txt"))

        def _read_tsv(member: tarfile.TarInfo) -> pd.DataFrame:
            raw = tf.extractfile(member)
            assert raw is not None
            lines = [
                ln
                for ln in raw.read().decode("utf-8", errors="replace").splitlines()
                if not ln.startswith("#")
            ]
            return pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str, low_memory=False)

        sample_df = _read_tsv(sample_m)
        expr_raw = _read_tsv(expr_m)

    sample_df = sample_df.copy()
    sample_id_col = "SAMPLE_ID"
    patient_id_col = "PATIENT_ID" if "PATIENT_ID" in sample_df.columns else sample_id_col
    st_col = "SAMPLE_TYPE" if "SAMPLE_TYPE" in sample_df.columns else ("SPECIMEN_TYPE" if "SPECIMEN_TYPE" in sample_df.columns else None)

    sample_df["sample_id"] = sample_df[sample_id_col].astype(str).str.strip()
    sample_df["patient_id"] = sample_df[patient_id_col].astype(str).str.strip()
    sample_df["sample_type"] = sample_df[st_col].fillna("").astype(str).str.strip() if st_col else ""

    if study_name == "TCGA-SARC":
        det = sample_df["CANCER_TYPE_DETAILED"].fillna("").astype(str).str.strip().str.lower()
        sample_df = sample_df[~det.isin(TCGA_EXCLUDED_SUBTYPES)].copy()
        sample_df["subtype"] = det.map(TCGA_SUBTYPE_MAP)
        sample_df = sample_df[sample_df["subtype"].notna()].copy()
    else:
        sample_df["subtype"] = "OS"

    sample_df["is_primary"] = [
        _is_primary_bulk_sample(st, sid)
        for st, sid in zip(sample_df["sample_type"], sample_df["sample_id"])
    ]
    sample_df = sample_df[sample_df["is_primary"]].copy()
    sample_df = sample_df.sort_values("sample_id").drop_duplicates(subset=["patient_id"], keep="first")

    # Parse gene matrix (genes x samples -> samples x genes)
    expr_cols = [c for c in expr_raw.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id"}]
    keep_sids = [sid for sid in sample_df["sample_id"].tolist() if sid in expr_cols]
    sample_df = sample_df[sample_df["sample_id"].isin(keep_sids)].set_index("sample_id")

    lookup: dict[str, str] = {}
    for g in panel_genes:
        lookup[g.upper()] = g
        for al in aliases.get(g, []):
            lookup[al.upper()] = g

    gene_syms = expr_raw["Hugo_Symbol"].fillna("").astype(str).str.strip().str.upper().map(lookup)
    valid_rows = gene_syms.notna()
    expr_sub = expr_raw.loc[valid_rows, keep_sids].apply(pd.to_numeric, errors="coerce")
    expr_sub.index = gene_syms[valid_rows].tolist()
    if expr_sub.index.duplicated().any():
        expr_sub = expr_sub.groupby(level=0).mean()

    expr_t = expr_sub.T.loc[sample_df.index]
    # Check scale: apply log2(max(x,0)+1) only if linear scale (max > 50)
    finite_vals = expr_t.to_numpy(dtype=np.float64)
    finite_vals = finite_vals[np.isfinite(finite_vals)]
    if finite_vals.size > 0 and float(np.nanmax(finite_vals)) > 50.0:
        expr_t = np.log2(np.maximum(expr_t.fillna(0.0), 0.0) + 1.0)
    else:
        expr_t = expr_t.fillna(0.0)

    return expr_t, sample_df[["patient_id", "subtype"]]


def _load_depmap_ss_expression(
    model_csv: Path,
    expr_csv: Path,
    genes: Sequence[str],
    aliases: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Load DepMap Synovial Sarcoma cell-line expression (already log2(TPM+1))."""
    models = pd.read_csv(model_csv, usecols=["ModelID", "PatientID", "CellLineName", "OncotreeSubtype"])
    ss = models[models["OncotreeSubtype"] == "Synovial Sarcoma"].copy()
    ss = ss.sort_values("ModelID").drop_duplicates(subset=["PatientID"], keep="first")
    ss_ids = set(ss["ModelID"].astype(str).tolist())

    # Match DepMap header format "GENE (ENTREZ)"
    header = pd.read_csv(expr_csv, nrows=0).columns.tolist()
    id_col = header[0]
    lookup: dict[str, str] = {}
    for g in genes:
        lookup[g.upper()] = g
        for al in aliases.get(g, []):
            lookup[al.upper()] = g

    col_to_gene: dict[str, str] = {}
    for col in header[1:]:
        sym = str(col).split(" (", 1)[0].strip().upper()
        if sym in lookup and lookup[sym] not in col_to_gene.values():
            col_to_gene[col] = lookup[sym]

    usecols = [id_col] + list(col_to_gene.keys())
    chunks = []
    for chunk in pd.read_csv(expr_csv, usecols=usecols, chunksize=250):
        sub = chunk[chunk[id_col].isin(ss_ids)]
        if not sub.empty:
            chunks.append(sub)
    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    df = df.set_index(id_col).rename(columns=col_to_gene)
    df.index.name = "ModelID"
    return df


def run_tme_domain_shift_test(
    cohorts: Sequence[CohortPseudoBulk],
    *,
    panel_yaml: Path,
    tcga_tarball: Path,
    target_os_tarball: Path,
    depmap_model_csv: Path | None = None,
    depmap_expr_csv: Path | None = None,
    c_reg: float = 0.1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run paired Full-Tumor vs Malignant-Only TME-stripping domain-shift test."""
    panel_genes, aliases = _load_panel_genes_and_aliases(panel_yaml)
    tcga_X, tcga_meta = _load_cbioportal_bulk_cohort(tcga_tarball, "TCGA-SARC", panel_genes, aliases)
    os_X, os_meta = _load_cbioportal_bulk_cohort(target_os_tarball, "TARGET-OS", panel_genes, aliases)
    bulk_genes = sorted(set(tcga_X.columns) & set(os_X.columns))
    train_X_all = pd.concat([tcga_X[bulk_genes], os_X[bulk_genes]], axis=0)
    train_y_all = pd.concat([tcga_meta["subtype"], os_meta["subtype"]], axis=0).tolist()

    # Load DepMap SS reference cell lines if available
    depmap_ss_all = pd.DataFrame()
    if depmap_model_csv is not None and depmap_expr_csv is not None:
        if depmap_model_csv.exists() and depmap_expr_csv.exists():
            depmap_ss_all = _load_depmap_ss_expression(depmap_model_csv, depmap_expr_csv, panel_genes, aliases)

    # Alias lookup for scRNA gene names (reverse map panel aliases -> canonical)
    sc_alias_to_canon: dict[str, str] = {}
    for g in panel_genes:
        sc_alias_to_canon[g.upper()] = g
        for al in aliases.get(g, []):
            sc_alias_to_canon[al.upper()] = g

    rows: list[dict[str, Any]] = []
    cohort_summaries: dict[str, Any] = {}

    for c in cohorts:
        if not c.specimen_tme_pairs:
            continue
        sc_gene_names = c.gene_names
        sc_canon_to_idx: dict[str, int] = {}
        for idx, g in enumerate(sc_gene_names):
            canon = sc_alias_to_canon.get(g.upper())
            if canon is not None and canon not in sc_canon_to_idx:
                sc_canon_to_idx[canon] = idx

        overlap_genes = [g for g in panel_genes if g in train_X_all.columns and g in sc_canon_to_idx]
        if not depmap_ss_all.empty:
            overlap_genes = [g for g in overlap_genes if g in depmap_ss_all.columns]
        if len(overlap_genes) < 20:
            logger.warning("Skipping TME-stripping for %s: only %d overlapping genes", c.cohort, len(overlap_genes))
            continue

        # Fit strictly on TCGA-SARC + TARGET-OS (zero scRNA or DepMap exposure)
        clf = StatelessZScoreLogReg(c_reg=c_reg).fit(train_X_all[overlap_genes], train_y_all)

        # Compute DepMap SS cell-line reference metrics & centroid
        depmap_ss_centroid: np.ndarray | None = None
        depmap_ref_stats: dict[str, Any] = {}
        if not depmap_ss_all.empty:
            dm_X = depmap_ss_all[overlap_genes].fillna(0.0)
            dm_z = per_sample_zscore(dm_X.to_numpy(dtype=np.float64))
            dm_unit = _row_l2_normalize(dm_z)
            depmap_ss_centroid = _row_l2_normalize(dm_unit.mean(axis=0, keepdims=True)).ravel()
            dm_metrics = clf.predict_metrics(dm_X, target_class="SS", external_centroid_unit=depmap_ss_centroid)
            depmap_ref_stats = {
                "n_depmap_ss_lines": int(len(dm_X)),
                "cell_line_ids": list(dm_X.index),
                "mean_p_SS": _safe_float(dm_metrics["p_SS"].mean()),
                "median_p_SS": _safe_float(dm_metrics["p_SS"].median()),
                "mean_centroid_cosine_dist_min": _safe_float(dm_metrics["centroid_cosine_dist_min"].mean()),
                "mean_centroid_cosine_dist_SS": _safe_float(dm_metrics["centroid_cosine_dist_SS"].mean()),
                "median_centroid_cosine_dist_SS": _safe_float(dm_metrics["centroid_cosine_dist_SS"].median()),
                "frac_pred_SS": _safe_float((dm_metrics["pred_subtype"] == "SS").mean()),
            }

        # Build Full-Tumor and Malignant-Only log2(CP10K+1) pseudo-bulk matrices
        col_indices = np.array([sc_canon_to_idx[g] for g in overlap_genes], dtype=np.int32)
        full_vecs = []
        mal_vecs = []
        pair_ids = []
        for pair in c.specimen_tme_pairs:
            # Normalize CP10K across ALL measured genes in the specimen, then slice overlap_genes
            full_log = _compute_log2_cp10k(pair["full_counts"])
            mal_log = _compute_log2_cp10k(pair["malignant_counts"])
            full_vecs.append(full_log[col_indices])
            mal_vecs.append(mal_log[col_indices])
            pair_ids.append(pair["specimen_id"])

        full_df = pd.DataFrame(np.vstack(full_vecs), index=pair_ids, columns=overlap_genes)
        mal_df = pd.DataFrame(np.vstack(mal_vecs), index=pair_ids, columns=overlap_genes)
        full_m = clf.predict_metrics(full_df, target_class="SS", external_centroid_unit=depmap_ss_centroid)
        mal_m = clf.predict_metrics(mal_df, target_class="SS", external_centroid_unit=depmap_ss_centroid)

        cohort_rows = []
        for pair in c.specimen_tme_pairs:
            sp = pair["specimen_id"]
            fm = full_m.loc[sp]
            mm = mal_m.loc[sp]
            cohort_rows.append(
                {
                    "cohort": c.cohort,
                    "platform": pair["platform"],
                    "sorting_protocol": pair["sorting_protocol"],
                    "specimen_id": sp,
                    "patient_id": pair["patient_id"],
                    "is_primary_patient_rep": bool(pair["is_primary_patient_rep"]),
                    "n_overlap_genes": int(len(overlap_genes)),
                    "n_malignant_cells": int(pair["n_malignant_cells"]),
                    "n_tme_cells": int(pair["n_tme_cells"]),
                    "tme_fraction": float(pair["tme_fraction"]),
                    "full_pred_subtype": str(fm["pred_subtype"]),
                    "mal_pred_subtype": str(mm["pred_subtype"]),
                    "full_p_SS": float(fm["p_SS"]),
                    "mal_p_SS": float(mm["p_SS"]),
                    "delta_p_SS_mal_minus_full": float(mm["p_SS"] - fm["p_SS"]),
                    "full_centroid_cosine_dist_min": float(fm["centroid_cosine_dist_min"]),
                    "mal_centroid_cosine_dist_min": float(mm["centroid_cosine_dist_min"]),
                    "delta_cos_dist_min_mal_minus_full": float(
                        mm["centroid_cosine_dist_min"] - fm["centroid_cosine_dist_min"]
                    ),
                    "full_centroid_cosine_dist_SS": float(fm["centroid_cosine_dist_SS"]),
                    "mal_centroid_cosine_dist_SS": float(mm["centroid_cosine_dist_SS"]),
                    "delta_cos_dist_SS_mal_minus_full": float(
                        mm["centroid_cosine_dist_SS"] - fm["centroid_cosine_dist_SS"]
                    ),
                    "full_depmap_ss_cos_dist": _safe_float(fm["depmap_ss_centroid_cosine_dist"]),
                    "mal_depmap_ss_cos_dist": _safe_float(mm["depmap_ss_centroid_cosine_dist"]),
                    "delta_depmap_ss_cos_dist_mal_minus_full": _safe_float(
                        mm["depmap_ss_centroid_cosine_dist"] - fm["depmap_ss_centroid_cosine_dist"]
                    ),
                }
            )
        rows.extend(cohort_rows)
        cdf = pd.DataFrame(cohort_rows)

        def _summarize_subset(sub: pd.DataFrame, label: str) -> dict[str, Any]:
            _, p_pss = _paired_wilcoxon(sub["mal_p_SS"], sub["full_p_SS"])
            _, p_cmin = _paired_wilcoxon(
                sub["mal_centroid_cosine_dist_min"], sub["full_centroid_cosine_dist_min"]
            )
            _, p_css = _paired_wilcoxon(
                sub["mal_centroid_cosine_dist_SS"], sub["full_centroid_cosine_dist_SS"]
            )
            p_dm = float("nan")
            if sub["mal_depmap_ss_cos_dist"].notna().all() and sub["full_depmap_ss_cos_dist"].notna().all():
                _, p_dm = _paired_wilcoxon(sub["mal_depmap_ss_cos_dist"], sub["full_depmap_ss_cos_dist"])
            return {
                "label": label,
                "n_pairs": int(len(sub)),
                "n_unique_patients": int(sub["patient_id"].nunique()),
                "sorting_protocol": str(sub["sorting_protocol"].iloc[0]),
                "n_overlap_genes": int(len(overlap_genes)),
                "mean_tme_fraction": _safe_float(sub["tme_fraction"].mean()),
                "full_frac_pred_SS": _safe_float((sub["full_pred_subtype"] == "SS").mean()),
                "mal_frac_pred_SS": _safe_float((sub["mal_pred_subtype"] == "SS").mean()),
                "mean_full_p_SS": _safe_float(sub["full_p_SS"].mean()),
                "mean_mal_p_SS": _safe_float(sub["mal_p_SS"].mean()),
                "mean_delta_p_SS": _safe_float(sub["delta_p_SS_mal_minus_full"].mean()),
                "p_wilcoxon_p_SS": _safe_float(p_pss),
                "mean_full_cos_dist_min": _safe_float(sub["full_centroid_cosine_dist_min"].mean()),
                "mean_mal_cos_dist_min": _safe_float(sub["mal_centroid_cosine_dist_min"].mean()),
                "mean_delta_cos_dist_min": _safe_float(sub["delta_cos_dist_min_mal_minus_full"].mean()),
                "p_wilcoxon_cos_dist_min": _safe_float(p_cmin),
                "mean_full_cos_dist_SS": _safe_float(sub["full_centroid_cosine_dist_SS"].mean()),
                "mean_mal_cos_dist_SS": _safe_float(sub["mal_centroid_cosine_dist_SS"].mean()),
                "mean_delta_cos_dist_SS": _safe_float(sub["delta_cos_dist_SS_mal_minus_full"].mean()),
                "p_wilcoxon_cos_dist_SS": _safe_float(p_css),
                "mean_full_depmap_ss_cos_dist": _safe_float(sub["full_depmap_ss_cos_dist"].mean()),
                "mean_mal_depmap_ss_cos_dist": _safe_float(sub["mal_depmap_ss_cos_dist"].mean()),
                "mean_delta_depmap_ss_cos_dist": _safe_float(
                    sub["delta_depmap_ss_cos_dist_mal_minus_full"].mean()
                ),
                "p_wilcoxon_depmap_ss_cos_dist": _safe_float(p_dm),
                "min_possible_p": _min_possible_wilcoxon_p(int(len(sub))),
            }

        primary_sub = cdf[cdf["is_primary_patient_rep"]].copy()
        summary_entry: dict[str, Any] = {
            "all_specimens": _summarize_subset(cdf, f"{c.cohort}_all_specimens"),
            "depmap_ss_reference": depmap_ref_stats,
        }
        if len(primary_sub) >= 1 and len(primary_sub) < len(cdf):
            summary_entry["primary_patient_dedup"] = _summarize_subset(
                primary_sub, f"{c.cohort}_primary_patients"
            )
        cohort_summaries[c.cohort] = summary_entry

    train_counts = pd.Series(train_y_all).value_counts().sort_index().to_dict()
    meta_out: dict[str, Any] = {
        "training_cohorts": ["TCGA-SARC", "TARGET-OS"],
        "training_n_samples": int(len(train_y_all)),
        "training_subtype_counts": {str(k): int(v) for k, v in train_counts.items()},
        "normalizer": "stateless_per_sample_zscore",
        "classifier": f"L2_multinomial_logreg_balanced_C{c_reg}",
        "panel_yaml": str(panel_yaml),
        "panel_n_genes_total": int(len(panel_genes)),
        "zero_scrna_exposure_during_training": True,
        "cohorts": cohort_summaries,
    }
    return pd.DataFrame(rows), meta_out


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _plot_summary_figure(
    expr_df: pd.DataFrame,
    tme_df: pd.DataFrame,
    tme_meta: Mapping[str, Any],
    out_path: Path,
) -> None:
    """Create a 3-panel 300 dpi publication-grade summary figure with zero overlap."""
    fig = plt.figure(figsize=(18.5, 7.6), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.35, 1.15], wspace=0.38)

    # Panel A: GPX4 & ferroptosis/seleno axis heatmap (GSE131309 Smart-seq2 mean patient pseudo-bulk)
    ax_a = fig.add_subplot(gs[0, 0])
    ct_order = ["Malignant", "CAF", "Macrophage", "T_NK", "Endothelial"]
    ct_labels = ["Mal", "CAF", "Mac", "T/NK", "Endo"]
    ss2_df = expr_df[expr_df["cohort"] == "GSE131309_SS_SmartSeq2"]
    ferro_genes = [g for g in FERROPTOSIS_SELENO_GENES if g in set(ss2_df["gene"])]
    if not ss2_df.empty and ferro_genes:
        piv = (
            ss2_df[ss2_df["gene"].isin(ferro_genes) & ss2_df["cell_type"].isin(ct_order)]
            .groupby(["gene", "cell_type"])["pseudo_bulk_log2_cp10k"]
            .mean()
            .unstack()
            .reindex(index=ferro_genes, columns=ct_order)
        )
        arr_a = piv.to_numpy(dtype=np.float64)
        vmax_a = float(max(1.5, np.nanmax(arr_a) * 1.05)) if np.isfinite(arr_a).any() else 2.0
        im = ax_a.imshow(arr_a, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax_a)
        ax_a.set_xticks(range(len(ct_order)))
        ax_a.set_xticklabels(ct_labels, fontsize=9)
        ax_a.set_yticks(range(len(ferro_genes)))
        ax_a.set_yticklabels(ferro_genes, fontsize=9.5, fontweight="bold")
        for r_i, g in enumerate(ferro_genes):
            for c_i, ct in enumerate(ct_order):
                val = piv.loc[g, ct]
                if pd.notna(val):
                    txt_color = "white" if val >= 0.62 * vmax_a else "#1a1a1a"
                    ax_a.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=txt_color)
        cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
        cbar.set_label("Mean patient log2(CP10K+1)", fontsize=8.5)
        ax_a.set_title("A. Ferroptosis / Seleno Axis\n(GSE131309 SS2, author-annotated)", fontsize=10.5, pad=10)
    else:
        ax_a.text(0.5, 0.5, "No SS2 ferroptosis data", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_axis_off()

    # Panel B: Pillar 1 Surfaceome & Benchmark targets heatmap (GSE131309 SS2)
    ax_b = fig.add_subplot(gs[0, 1])
    focus_surf = [
        "ADAM12", "LRRC15", "FAP", "CD248", "CD276", "PRAME", "FZD10", "CD70",
        "NECTIN3", "OPN3", "ULBP2", "SLCO5A1", "GPC3", "ROR1", "ROR2", "CSPG4",
        "MCAM", "B4GALNT1", "FGFR4",
    ]
    surf_present = [g for g in focus_surf if g in set(ss2_df["gene"])]
    if not ss2_df.empty and surf_present:
        piv_b = (
            ss2_df[ss2_df["gene"].isin(surf_present) & ss2_df["cell_type"].isin(ct_order)]
            .groupby(["gene", "cell_type"])["pseudo_bulk_log2_cp10k"]
            .mean()
            .unstack()
            .reindex(index=surf_present, columns=ct_order)
        )
        arr_b = piv_b.to_numpy(dtype=np.float64)
        vmax_b = float(max(2.0, np.nanmax(arr_b) * 1.05)) if np.isfinite(arr_b).any() else 4.0
        im_b = ax_b.imshow(arr_b, aspect="auto", cmap="PuBuGn", vmin=0, vmax=vmax_b)
        ax_b.set_xticks(range(len(ct_order)))
        ax_b.set_xticklabels(ct_labels, fontsize=9)
        ax_b.set_yticks(range(len(surf_present)))
        ax_b.set_yticklabels(surf_present, fontsize=8.5)
        for r_i, g in enumerate(surf_present):
            for c_i, ct in enumerate(ct_order):
                val = piv_b.loc[g, ct]
                if pd.notna(val):
                    txt_color = "white" if val >= 0.58 * vmax_b else "#1a1a1a"
                    ax_b.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=6.8, color=txt_color)
        cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)
        cbar_b.set_label("Mean patient log2(CP10K+1)", fontsize=8.5)
        ax_b.set_title("B. Surfaceome & Benchmark Targets\n(GSE131309 SS2, patient pseudo-bulk)", fontsize=10.5, pad=10)
    else:
        ax_b.text(0.5, 0.5, "No SS2 surfaceome data", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_axis_off()

    # Panel C: Paired TME-stripping domain-shift (Full-Tumor vs Malignant-Only cos dist to DepMap SS centroid)
    ax_c = fig.add_subplot(gs[0, 2])
    if not tme_df.empty:
        use_col_full = "full_centroid_cosine_dist_SS"
        use_col_mal = "mal_centroid_cosine_dist_SS"
        ylabel = "Cosine dist to TCGA-SS centroid\n(lower = closer to SS bulk)"
        if tme_df["full_depmap_ss_cos_dist"].notna().all():
            use_col_full = "full_depmap_ss_cos_dist"
            use_col_mal = "mal_depmap_ss_cos_dist"
            ylabel = "Cosine dist to DepMap SS centroid\n(lower = closer to SS cell lines)"

        palette = {
            "GSE131309_SS_SmartSeq2": ("#1f77b4", "SS2 (CD45 sorted)"),
            "GSE131309_SS_10x": ("#d95f02", "10x (unsorted)"),
        }
        seen_labels: set[str] = set()
        for _, row in tme_df.iterrows():
            coh = str(row["cohort"])
            color, leg_label = palette.get(coh, ("#555555", coh))
            lbl = leg_label if leg_label not in seen_labels else None
            seen_labels.add(leg_label)
            ax_c.plot(
                [0, 1],
                [row[use_col_full], row[use_col_mal]],
                color=color,
                alpha=0.75,
                linewidth=1.6,
                marker="o",
                markersize=6,
                label=lbl,
            )

        # Annotate SS2 primary-patient median shift & p-value
        ss2_sub = tme_df[tme_df["cohort"] == "GSE131309_SS_SmartSeq2"]
        if not ss2_sub.empty:
            ss2_meta = tme_meta.get("cohorts", {}).get("GSE131309_SS_SmartSeq2", {})
            key_blk = "primary_patient_dedup" if "primary_patient_dedup" in ss2_meta else "all_specimens"
            blk = ss2_meta.get(key_blk, {})
            p_key = "p_wilcoxon_depmap_ss_cos_dist" if use_col_full == "full_depmap_ss_cos_dist" else "p_wilcoxon_cos_dist_SS"
            d_key = "mean_delta_depmap_ss_cos_dist" if use_col_full == "full_depmap_ss_cos_dist" else "mean_delta_cos_dist_SS"
            pv = blk.get(p_key)
            dv = blk.get(d_key)
            if pv is not None and dv is not None:
                ax_c.text(
                    0.5,
                    0.04,
                    f"SS2 patients (n={blk.get('n_pairs', len(ss2_sub))}): Δ={dv:+.3f}, p={pv:.4g}",
                    transform=ax_c.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    bbox={"boxstyle": "round,pad=0.3", "fc": "#f8f9fa", "ec": "#cccccc"},
                )
        ax_c.set_xticks([0, 1])
        ax_c.set_xticklabels(["Full-Tumor\npseudo-bulk", "Malignant-Only\npseudo-bulk"], fontsize=9.5)
        ax_c.set_xlim(-0.25, 1.25)
        ax_c.set_ylabel(ylabel, fontsize=9)
        ax_c.grid(axis="y", linestyle="--", alpha=0.35)
        ax_c.legend(frameon=True, fontsize=8.3, loc="upper right")
        ax_c.set_title("C. TME-Stripping Domain-Shift Test\n(TCGA+TARGET trained, zero scRNA fit)", fontsize=10.5, pad=10)
    else:
        ax_c.text(0.5, 0.5, "No TME-stripping pairs", ha="center", va="center", transform=ax_c.transAxes)
        ax_c.set_axis_off()

    fig.suptitle(
        "scRNA-seq Malignant-vs-TME Dissection (Patient-Level Pseudo-Bulk; Research Use Only)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_analyze_scrna_dissection(
    config: PipelineConfig,
    base_dir: Path,
) -> dict[str, Any]:
    """Run Item 3 scRNA-seq Malignant-vs-TME dissection and emit all artifacts."""
    base_dir = Path(base_dir).resolve()
    sc_cfg = config.statistics.scrna_dissection
    scrna_dir = base_dir / sc_cfg.raw_dir
    results_dir = base_dir / "results"
    proc_dir = base_dir / "data" / "processed"
    results_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    inputs_prov: dict[str, Any] = {}
    cohorts: list[CohortPseudoBulk] = []

    def _record_input(key: str, path: Path) -> None:
        if path.exists():
            inputs_prov[key] = {
                "filename": path.name,
                "path": str(path.relative_to(base_dir)) if path.is_relative_to(base_dir) else str(path),
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            }

    # 1. Primary: GSE131309 Smart-seq2
    ss2_ann = scrna_dir / sc_cfg.gse131309_ss2_annotations
    ss2_cnt = scrna_dir / sc_cfg.gse131309_ss2_counts
    if ss2_ann.exists() and ss2_cnt.exists():
        _record_input("gse131309_ss2_annotations", ss2_ann)
        _record_input("gse131309_ss2_counts", ss2_cnt)
        logger.info("Loading GSE131309 Smart-seq2 (%s)...", ss2_cnt.name)
        cohorts.append(
            load_gse131309_cohort(
                ss2_ann,
                ss2_cnt,
                cohort_name="GSE131309_SS_SmartSeq2",
                platform="Smart-seq2",
                sorting_protocol="CD45_FACS_sorted",
                min_cells_per_group=sc_cfg.min_cells_per_group,
                min_tme_strip_cells=sc_cfg.min_tme_strip_cells,
            )
        )
    else:
        logger.warning("GSE131309 Smart-seq2 files missing under %s", scrna_dir)

    # 2. Primary: GSE131309 10x (unsorted)
    x10_ann = scrna_dir / sc_cfg.gse131309_10x_annotations
    x10_cnt = scrna_dir / sc_cfg.gse131309_10x_counts
    if x10_ann.exists() and x10_cnt.exists():
        _record_input("gse131309_10x_annotations", x10_ann)
        _record_input("gse131309_10x_counts", x10_cnt)
        logger.info("Loading GSE131309 10x (%s)...", x10_cnt.name)
        cohorts.append(
            load_gse131309_cohort(
                x10_ann,
                x10_cnt,
                cohort_name="GSE131309_SS_10x",
                platform="10x_3prime",
                sorting_protocol="unsorted",
                min_cells_per_group=sc_cfg.min_cells_per_group,
                min_tme_strip_cells=sc_cfg.min_tme_strip_cells,
            )
        )
    else:
        logger.warning("GSE131309 10x files missing under %s", scrna_dir)

    # 3. Secondary: GSE152048 Osteosarcoma 10x (marker_inferred!)
    os_tarballs: dict[str, Path] = {}
    for sample_id in sc_cfg.gse152048_samples:
        tar_path = scrna_dir / f"GSE152048_{sample_id}.matrix.tar.gz"
        if tar_path.exists():
            os_tarballs[sample_id] = tar_path
            _record_input(f"gse152048_{sample_id}", tar_path)
    if os_tarballs:
        logger.info("Loading GSE152048 Osteosarcoma 10x samples: %s", sorted(os_tarballs.keys()))
        cohorts.append(
            load_gse152048_cohort(
                os_tarballs,
                cohort_name="GSE152048_OS_10x",
                min_genes_per_cell=sc_cfg.os_min_genes_per_cell,
                min_counts_per_cell=sc_cfg.os_min_counts_per_cell,
                min_cells_per_group=sc_cfg.min_cells_per_group,
            )
        )

    if not cohorts:
        audit_empty = {
            "enabled": True,
            "source_present": False,
            "research_use_only": True,
            "inputs": inputs_prov,
            "note": f"No scRNA-seq files found under {scrna_dir}",
        }
        _write_strict_json(proc_dir / "scrna_dissection_audit.json", audit_empty)
        return audit_empty

    # 4. Build patient x cell_type pseudo-bulk table and paired Wilcoxon audit
    expr_df = build_compartment_expression_table(cohorts, ALL_TARGET_GENES)
    origin_df = run_target_origin_audit(expr_df, contrasts=TME_CONTRASTS)

    # 5. TME-stripping domain-shift test on GSE131309
    panel_yaml = base_dir / sc_cfg.classifier_panel_yaml
    tcga_tar = base_dir / sc_cfg.tcga_sarc_panel_tarball
    target_os_tar = base_dir / sc_cfg.target_os_panel_tarball
    depmap_model_csv = base_dir / "data" / "raw" / (config.data.files.model.filename or "Model.csv")
    depmap_expr_csv = (
        base_dir / "data" / "raw" / (config.data.files.omics_expression.filename or "OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    )

    tme_df = pd.DataFrame()
    tme_meta: dict[str, Any] = {"skipped": True, "reason": "classifier reference files missing"}
    if panel_yaml.exists() and tcga_tar.exists() and target_os_tar.exists():
        _record_input("classifier_panel_yaml", panel_yaml)
        _record_input("tcga_sarc_panel_tarball", tcga_tar)
        _record_input("target_os_panel_tarball", target_os_tar)
        if depmap_model_csv.exists():
            _record_input("depmap_model_csv", depmap_model_csv)
        if depmap_expr_csv.exists():
            _record_input("depmap_expression_csv", depmap_expr_csv)
        logger.info("Running TME-stripping domain-shift test...")
        tme_df, tme_meta = run_tme_domain_shift_test(
            cohorts,
            panel_yaml=panel_yaml,
            tcga_tarball=tcga_tar,
            target_os_tarball=target_os_tar,
            depmap_model_csv=depmap_model_csv if depmap_model_csv.exists() else None,
            depmap_expr_csv=depmap_expr_csv if depmap_expr_csv.exists() else None,
            c_reg=sc_cfg.classifier_c_reg,
        )
    else:
        logger.warning(
            "Skipping TME-stripping: panel_yaml=%s tcga=%s target=%s",
            panel_yaml.exists(),
            tcga_tar.exists(),
            target_os_tar.exists(),
        )

    # 6. Write outputs
    comp_csv = results_dir / "scrna_compartment_expression.csv"
    orig_csv = results_dir / "scrna_target_origin_audit.csv"
    tme_csv = results_dir / "scrna_tme_domain_shift.csv"
    fig_png = results_dir / "scrna_dissection_summary.png"

    tme_df_out = (
        tme_df
        if not tme_df.empty
        else pd.DataFrame(
            columns=[
                "cohort",
                "platform",
                "sorting_protocol",
                "specimen_id",
                "patient_id",
                "is_primary_patient_rep",
                "n_overlap_genes",
                "n_malignant_cells",
                "n_tme_cells",
                "tme_fraction",
                "full_pred_subtype",
                "mal_pred_subtype",
                "full_p_SS",
                "mal_p_SS",
                "delta_p_SS_mal_minus_full",
                "full_centroid_cosine_dist_min",
                "mal_centroid_cosine_dist_min",
                "delta_cos_dist_min_mal_minus_full",
                "full_centroid_cosine_dist_SS",
                "mal_centroid_cosine_dist_SS",
                "delta_cos_dist_SS_mal_minus_full",
                "full_depmap_ss_cos_dist",
                "mal_depmap_ss_cos_dist",
                "delta_depmap_ss_cos_dist_mal_minus_full",
            ]
        )
    )
    expr_df.to_csv(comp_csv, index=False)
    origin_df.to_csv(orig_csv, index=False)
    tme_df_out.to_csv(tme_csv, index=False)
    _plot_summary_figure(expr_df, tme_df, tme_meta, fig_png)

    # Build concise key highlights for audit JSON
    highlights: dict[str, Any] = {}
    for cohort_name in sorted(set(origin_df["cohort"])) if not origin_df.empty else []:
        sub = origin_df[origin_df["cohort"] == cohort_name]
        gpx4_rows = sub[sub["gene"] == "GPX4"]
        adam12_rows = sub[sub["gene"] == "ADAM12"]
        highlights[cohort_name] = {
            "n_genes_tested": int(sub["gene"].nunique()),
            "n_gene_contrast_rows": int(len(sub)),
            "n_fdr_lt_005": int((sub["fdr_bh"] < 0.05).sum()),
            "gpx4_dominant_compartment": (
                str(gpx4_rows["dominant_compartment"].iloc[0]) if not gpx4_rows.empty else "unmeasured"
            ),
            "gpx4_vs_macrophage": (
                gpx4_rows[gpx4_rows["contrast"] == "Malignant_vs_Macrophage"]
                .iloc[0][
                    [
                        "n_patients_paired",
                        "mean_log2_cp10k_malignant",
                        "mean_log2_cp10k_tme",
                        "mean_diff_mal_minus_tme",
                        "p_value",
                        "fdr_bh",
                    ]
                ]
                .to_dict()
                if not gpx4_rows[gpx4_rows["contrast"] == "Malignant_vs_Macrophage"].empty
                else None
            ),
            "adam12_dominant_compartment": (
                str(adam12_rows["dominant_compartment"].iloc[0]) if not adam12_rows.empty else "unmeasured"
            ),
            "adam12_vs_caf": (
                adam12_rows[adam12_rows["contrast"] == "Malignant_vs_CAF"]
                .iloc[0][
                    [
                        "n_patients_paired",
                        "mean_log2_cp10k_malignant",
                        "mean_log2_cp10k_tme",
                        "mean_diff_mal_minus_tme",
                        "p_value",
                        "fdr_bh",
                    ]
                ]
                .to_dict()
                if not adam12_rows[adam12_rows["contrast"] == "Malignant_vs_CAF"].empty
                else None
            ),
        }

    audit = {
        "enabled": True,
        "source_present": True,
        "research_use_only": True,
        "statistical_unit": "patient_x_cell_type_pseudo_bulk",
        "no_cell_level_pseudoreplication": True,
        "min_cells_per_group": int(sc_cfg.min_cells_per_group),
        "min_tme_strip_cells": int(sc_cfg.min_tme_strip_cells),
        "target_genes": {
            "ferroptosis_seleno": list(FERROPTOSIS_SELENO_GENES),
            "surfaceome_benchmark": list(SURFACEOME_BENCHMARK_GENES),
            "aliases_applied": dict(TARGET_GENE_ALIASES),
            "false_alias_note": "SLA (Src-like adaptor) is NOT mapped to SEPSECS.",
        },
        "annotation_policy": {
            "GSE131309_SS_SmartSeq2": "author_annotated",
            "GSE131309_SS_10x": "author_annotated",
            "GSE152048_OS_10x": "marker_inferred (exploratory only; NOT author-annotated)",
        },
        "inputs": inputs_prov,
        "cohorts": {c.cohort: c.qc_summary for c in cohorts},
        "dropped_groups_count": int(sum(len(c.dropped_groups) for c in cohorts)),
        "dropped_groups": [g for c in cohorts for g in c.dropped_groups],
        "origin_highlights": highlights,
        "tme_domain_shift": tme_meta,
        "outputs": {
            "scrna_compartment_expression": comp_csv.name,
            "scrna_target_origin_audit": orig_csv.name,
            "scrna_tme_domain_shift": tme_csv.name,
            "scrna_dissection_summary": fig_png.name,
        },
    }
    _write_strict_json(proc_dir / "scrna_dissection_audit.json", audit)
    logger.info("scRNA-seq dissection complete: %d cohorts, %d origin rows, %d TME-strip pairs", len(cohorts), len(origin_df), len(tme_df))
    return audit
