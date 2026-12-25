"""Phase 3A: Independent external validation using CTRP v2 and GDSC1/GDSC2."""

from __future__ import annotations

import json
import logging
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.analyze_confounders import (
    build_model_covariates,
    compute_confounder_stats_for_matrix,
    compute_proliferation_score,
    load_omics_gene_matrix,
)
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import build_modality_cohort, parse_gene_column

logger = logging.getLogger(__name__)

SELENO_CORE_GENES: tuple[str, ...] = (
    "PSTK",
    "SEPSECS",
    "EEFSEC",
    "SECISBP2",
    "TXNRD1",
    "GPX4",
)

_COMPOUND_ALIAS_MAP: dict[str, str] = {
    "1s3rrsl3": "RSL3",
    "rsl3": "RSL3",
    "1s3rrsl": "RSL3",
    "ml210": "ML210",
    "ml162": "ML162",
    "erastin": "ERASTIN",
    "fin56": "FIN56",
    "pitavastatin": "PITAVASTATIN",
    "fluvastatin": "FLUVASTATIN",
    "talazoparib": "TALAZOPARIB",
    "olaparib": "OLAPARIB",
    "niraparib": "NIRAPARIB",
    "melphalan": "MELPHALAN",
    "methotrexate": "METHOTREXATE",
    "topotecan": "TOPOTECAN",
    "trifluridine": "TRIFLURIDINE",
    "voreloxin": "VORELOXIN",
    "trilaciclib": "TRILACICLIB",
}

_SUBTYPE_SLUG_TO_COL: tuple[tuple[str, str], ...] = (
    ("ewing_sarcoma", "mean_ewing"),
    ("undifferentiated_pleomorphic_sarcoma_malignant", "mean_ups"),
    ("synovial_sarcoma", "mean_synovial"),
    ("osteosarcoma", "mean_osteo"),
    ("liposarcoma", "mean_lipo"),
    ("rhabdomyosarcoma", "mean_rms"),
)

OVERLAP_COLS: list[str] = [
    "dataset",
    "cohort",
    "drug_name",
    "status",
    "n_external_sarcoma",
    "n_prism_overlap_any",
    "n_prism_overlap_same_drug",
    "n_independent_non_prism_any",
    "n_independent_non_prism_same_drug",
]

CTRP_OUT_COLS: list[str] = [
    "dataset",
    "cohort",
    "drug_name",
    "source_drug_name",
    "drug_group",
    "status",
    "n_sarcoma",
    "n_control",
    "sarcoma_mean_auc",
    "control_mean_auc",
    "mean_diff_auc",
    "ci95_low",
    "ci95_high",
    "welch_p",
    "mwu_p",
    "panel_bh_fdr_welch",
    "tech_adj_beta",
    "tech_adj_p",
    "full_adj_beta",
    "full_adj_p",
    "panel_bh_fdr_hc3_full",
    "fdr_scope",
    "sarcoma_median_ic50_uM",
    "control_median_ic50_uM",
    "ic50_fold_selectivity",
    "mean_ewing",
    "mean_ups",
    "mean_synovial",
    "mean_osteo",
    "mean_lipo",
    "mean_rms",
    "crispr_gpx4_n",
    "crispr_gpx4_rho",
    "crispr_gpx4_p",
    "crispr_seleno_n",
    "crispr_seleno_rho",
    "crispr_seleno_p",
]

GDSC_OUT_COLS: list[str] = [
    "dataset",
    "cohort",
    "drug_name",
    "source_drug_name",
    "status",
    "n_sarcoma",
    "n_control",
    "sarcoma_mean_auc",
    "control_mean_auc",
    "mean_diff_auc",
    "ci95_low",
    "ci95_high",
    "welch_p",
    "mwu_p",
    "panel_bh_fdr_welch",
    "tech_adj_beta",
    "tech_adj_p",
    "full_adj_beta",
    "full_adj_p",
    "panel_bh_fdr_hc3_full",
    "fdr_scope",
    "sarcoma_median_ic50_uM",
    "control_median_ic50_uM",
    "ic50_fold_selectivity",
]


def _norm_alnum(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(val).strip().lower())


def _canonical_drug_name(val: object) -> str:
    key = _norm_alnum(val)
    if key in _COMPOUND_ALIAS_MAP:
        return _COMPOUND_ALIAS_MAP[key]
    raw = str(val or "").strip().upper()
    return raw


def _slugify_disease(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return s[:45].rstrip("_")


def _welch_diff_ci95(x_vals: np.ndarray, y_vals: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean_diff, ci95_low, ci95_high, welch_p) for x - y."""
    x = x_vals[np.isfinite(x_vals)]
    y = y_vals[np.isfinite(y_vals)]
    n1, n2 = x.size, y.size
    if n1 < 1 or n2 < 1:
        return np.nan, np.nan, np.nan, np.nan
    diff = float(np.mean(x) - np.mean(y))
    if n1 < 2 or n2 < 2:
        return diff, np.nan, np.nan, np.nan
    v1 = float(np.var(x, ddof=1))
    v2 = float(np.var(y, ddof=1))
    se2 = v1 / n1 + v2 / n2
    if not np.isfinite(se2) or se2 <= 1e-24:
        p = 1.0 if np.isclose(diff, 0.0, atol=1e-12) else 0.0
        return diff, diff, diff, p
    se = float(np.sqrt(se2))
    denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
    df = float((se2**2) / denom) if denom > 0 else float(n1 + n2 - 2)
    t_crit = float(stats.t.ppf(0.975, df))
    p_val = float(2.0 * stats.t.sf(abs(diff / se), df))
    p_val = min(max(p_val, 0.0), 1.0) if np.isfinite(p_val) else 1.0
    return diff, diff - t_crit * se, diff + t_crit * se, p_val


def _safe_mwu(x_vals: np.ndarray, y_vals: np.ndarray) -> float:
    x = x_vals[np.isfinite(x_vals)]
    y = y_vals[np.isfinite(y_vals)]
    if x.size < 2 or y.size < 2:
        return np.nan
    if np.allclose(x, x[0]) and np.allclose(y, y[0]) and np.isclose(x[0], y[0]):
        return 1.0
    try:
        _, p_raw = stats.mannwhitneyu(x, y, alternative="two-sided")
        return float(min(max(p_raw, 0.0), 1.0)) if np.isfinite(p_raw) else 1.0
    except ValueError:
        return 1.0


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if xv.size < 5 or np.allclose(xv, xv[0]) or np.allclose(yv, yv[0]):
        return int(xv.size), np.nan, np.nan
    res = stats.spearmanr(xv, yv)
    rho = float(res.statistic) if np.isfinite(res.statistic) else np.nan
    p = float(res.pvalue) if np.isfinite(res.pvalue) else np.nan
    return int(xv.size), rho, p


def _bh_adjust(p_values: Sequence[float]) -> list[float]:
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(arr)
    if np.any(ok):
        _, adj, _, _ = multipletests(np.clip(arr[ok], 0.0, 1.0), method="fdr_bh")
        out[ok] = adj
    return [float(v) if np.isfinite(v) else np.nan for v in out]


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def load_ctrp_v2_table(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CTRP v2 from ORCESTRA `.rds` or flat `.csv`/`.tsv`.

    Standardizes sensitivity to `auc` where **lower AUC = more sensitive**.
    For ORCESTRA `aac_recomputed` (higher = more sensitive, [0, 1]), converts `auc = 1 - aac_recomputed`.
    """
    meta: dict[str, Any] = {"source_file": path.name, "polarity_conversion": "none"}
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(), meta

    suf = path.suffix.lower()
    if suf in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suf in {".tsv", ".txt"} else ","
        df = pd.read_csv(path, sep=sep, low_memory=False)
        lower_map = {str(c).lower(): str(c) for c in df.columns}
        out = pd.DataFrame(
            {
                "dataset": "CTRPv2",
                "cell_line_name": df[lower_map["cell_line"]].astype(str) if "cell_line" in lower_map else df[lower_map.get("cell_line_name", df.columns[0])].astype(str),
                "rrid": df[lower_map["rrid"]].astype(str) if "rrid" in lower_map else "",
                "source_drug_name": df[lower_map["drug_name"]].astype(str) if "drug_name" in lower_map else "",
            }
        )
        if "auc" in lower_map:
            out["auc"] = pd.to_numeric(df[lower_map["auc"]], errors="coerce")
            meta["polarity_conversion"] = "input_auc_lower_is_more_sensitive"
        elif "aac" in lower_map:
            out["auc"] = 1.0 - pd.to_numeric(df[lower_map["aac"]], errors="coerce")
            meta["polarity_conversion"] = "auc = 1.0 - aac"
        else:
            out["auc"] = np.nan
        out["ic50_uM"] = pd.to_numeric(df[lower_map["ic50_um"]], errors="coerce") if "ic50_um" in lower_map else np.nan
        out["drug_name"] = out["source_drug_name"].map(_canonical_drug_name)
        return out.dropna(subset=["auc"]), meta

    if suf == ".rds":
        import rdata  # lazy import so tests without rds remain fast

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = rdata.parser.parse_file(str(path))
            pset = rdata.conversion.convert(parsed, default_encoding="utf-8")

        sens_info = pset.sensitivity["info"].copy()
        sens_prof = pset.sensitivity["profiles"].copy()
        cell_df = pset.cell.copy()

        # Normalize string-typed numpy column names
        sens_info.columns = [str(c) for c in sens_info.columns]
        sens_prof.columns = [str(c) for c in sens_prof.columns]
        cell_df.columns = [str(c) for c in cell_df.columns]

        joined = sens_info[["cellid", "drugid"]].join(sens_prof, how="inner")
        if "aac_recomputed" in joined.columns:
            aac = pd.to_numeric(joined["aac_recomputed"], errors="coerce")
            auc = 1.0 - aac
            meta["polarity_conversion"] = "auc = 1.0 - aac_recomputed (lower = more sensitive)"
            if "ic50_recomputed" in joined.columns:
                ic_raw = pd.to_numeric(joined["ic50_recomputed"], errors="coerce")
                ok = aac.notna() & ic_raw.notna() & np.isfinite(ic_raw) & (ic_raw > 0)
                if ok.sum() >= 50:
                    corr_val = float(aac[ok].corr(np.log10(ic_raw[ok])))
                    meta["aac_vs_log10_ic50_corr"] = corr_val
        elif "aac_published" in joined.columns:
            aac_pub = pd.to_numeric(joined["aac_published"], errors="coerce")
            # CTRP published AAC is 0..100 or 0..16; normalize cautiously if >1.5
            scale = 100.0 if float(aac_pub.quantile(0.99)) > 2.0 else 1.0
            auc = 1.0 - (aac_pub / scale)
            meta["polarity_conversion"] = f"auc = 1.0 - aac_published/{scale:g}"
        else:
            raise ValueError("CTRPv2.rds missing aac_recomputed and aac_published columns.")

        ic50_col = "ic50_recomputed" if "ic50_recomputed" in joined.columns else ("ec50_published" if "ec50_published" in joined.columns else None)
        ic50_uM = pd.to_numeric(joined[ic50_col], errors="coerce") if ic50_col else np.nan
        if isinstance(ic50_uM, pd.Series):
            ic50_uM = ic50_uM.where(np.isfinite(ic50_uM) & (ic50_uM > 0), np.nan)

        cell_meta = cell_df.copy()
        cell_meta["cellid"] = cell_meta["cellid"].astype(str) if "cellid" in cell_meta.columns else cell_meta.index.astype(str)
        cell_meta = cell_meta.drop_duplicates(subset=["cellid"]).set_index("cellid")
        rrid_col = "Cellosaurus.Accession.id" if "Cellosaurus.Accession.id" in cell_meta.columns else None
        name_col = "ccl_name" if "ccl_name" in cell_meta.columns else None

        cid_series = joined["cellid"].astype(str)
        out = pd.DataFrame(
            {
                "dataset": "CTRPv2",
                "cell_line_name": (
                    cell_meta[name_col].reindex(cid_series).fillna(cid_series).to_numpy()
                    if name_col
                    else cid_series.to_numpy()
                ),
                "rrid": (
                    cell_meta[rrid_col].reindex(cid_series).fillna("").astype(str).to_numpy()
                    if rrid_col
                    else ""
                ),
                "source_drug_name": joined["drugid"].astype(str).to_numpy(),
                "auc": auc.to_numpy(dtype=np.float64),
                "ic50_uM": ic50_uM.to_numpy(dtype=np.float64) if isinstance(ic50_uM, pd.Series) else np.nan,
            }
        )
        out["drug_name"] = out["source_drug_name"].map(_canonical_drug_name)
        out = out.dropna(subset=["auc"])
        out = out[np.isfinite(out["auc"])]
        meta["n_rows_valid"] = int(len(out))
        meta["n_unique_drugs"] = int(out["source_drug_name"].nunique())
        meta["n_unique_cells"] = int(out["cell_line_name"].nunique())
        return out, meta

    raise ValueError(f"Unsupported CTRP file format: {path}")


def load_gdsc_table(path: Path, dataset_label: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load GDSC2/GDSC1 fitted dose-response table (`.xlsx`, `.csv`, `.tsv`)."""
    meta: dict[str, Any] = {"source_file": path.name, "dataset": dataset_label, "polarity_conversion": "native_gdsc_auc (lower = more sensitive)"}
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(), meta

    suf = path.suffix.lower()
    if suf in {".xlsx", ".xls"}:
        df = pd.read_excel(path, engine="openpyxl")
    else:
        sep = "\t" if suf in {".tsv", ".txt"} else ","
        df = pd.read_csv(path, sep=sep, low_memory=False)

    df.columns = [str(c).strip().upper() for c in df.columns]
    auc = pd.to_numeric(df["AUC"], errors="coerce") if "AUC" in df.columns else pd.Series(np.nan, index=df.index)
    if "LN_IC50" in df.columns:
        ln_ic = pd.to_numeric(df["LN_IC50"], errors="coerce")
        ic50_uM = np.exp(ln_ic.clip(-20, 20))
        ic50_uM = ic50_uM.where(np.isfinite(ln_ic), np.nan)
    elif "IC50_UM" in df.columns:
        ic50_uM = pd.to_numeric(df["IC50_UM"], errors="coerce")
    else:
        ic50_uM = pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(
        {
            "dataset": dataset_label,
            "sanger_model_id": df["SANGER_MODEL_ID"].fillna("").astype(str).str.strip() if "SANGER_MODEL_ID" in df.columns else "",
            "cosmic_id": pd.to_numeric(df["COSMIC_ID"], errors="coerce") if "COSMIC_ID" in df.columns else np.nan,
            "cell_line_name": df["CELL_LINE_NAME"].fillna("").astype(str).str.strip() if "CELL_LINE_NAME" in df.columns else "",
            "source_drug_name": df["DRUG_NAME"].fillna("").astype(str).str.strip() if "DRUG_NAME" in df.columns else "",
            "auc": auc,
            "ic50_uM": ic50_uM,
        }
    )
    out["drug_name"] = out["source_drug_name"].map(_canonical_drug_name)
    out = out.dropna(subset=["auc"])
    out = out[np.isfinite(out["auc"])]
    meta["n_rows_valid"] = int(len(out))
    meta["n_unique_drugs"] = int(out["source_drug_name"].nunique())
    meta["n_unique_cells"] = int(out["cell_line_name"].nunique())
    return out, meta


def map_external_to_depmap(
    ext_df: pd.DataFrame,
    model_df: pd.DataFrame,
    *,
    mode: str,
) -> pd.DataFrame:
    """Map CTRP/GDSC cell-line rows to DepMap `ModelID` deterministically."""
    if ext_df.empty or model_df.empty:
        return pd.DataFrame(columns=list(ext_df.columns) + ["ModelID", "map_method"])

    m = model_df.copy()
    m["ModelID"] = m["ModelID"].astype(str).str.strip()
    m = m.drop_duplicates(subset=["ModelID"])

    sanger_map: dict[str, str] = {}
    if "SangerModelID" in m.columns:
        for mid, val in zip(m["ModelID"], m["SangerModelID"]):
            if pd.notna(val) and str(val).strip():
                sanger_map[str(val).strip().upper()] = mid

    cosmic_map: dict[int, str] = {}
    if "COSMICID" in m.columns:
        for mid, val in zip(m["ModelID"], pd.to_numeric(m["COSMICID"], errors="coerce")):
            if pd.notna(val) and np.isfinite(val):
                cosmic_map[int(val)] = mid

    rrid_map: dict[str, str] = {}
    if "RRID" in m.columns:
        for mid, val in zip(m["ModelID"], m["RRID"]):
            if pd.notna(val) and str(val).strip():
                rrid_map[str(val).strip().upper()] = mid

    name_map: dict[str, str] = {}
    for col in ("StrippedCellLineName", "CellLineName", "CCLEName"):
        if col not in m.columns:
            continue
        for mid, val in zip(m["ModelID"], m[col]):
            if pd.isna(val):
                continue
            raw = str(val).strip()
            if col == "CCLEName" and "_" in raw:
                raw = raw.split("_", 1)[0]
            k = _norm_alnum(raw)
            if k and k not in name_map:
                name_map[k] = mid

    mapped_ids: list[str] = []
    methods: list[str] = []
    for _, r in ext_df.iterrows():
        mid = ""
        method = "unmapped"
        if mode == "gdsc":
            smid = str(r.get("sanger_model_id", "") or "").strip().upper()
            if smid and smid in sanger_map:
                mid, method = sanger_map[smid], "sanger_model_id"
            if not mid and pd.notna(r.get("cosmic_id")) and np.isfinite(float(r["cosmic_id"])):
                cid = int(float(r["cosmic_id"]))
                if cid in cosmic_map:
                    mid, method = cosmic_map[cid], "cosmic_id"
        elif mode == "ctrp":
            rrid = str(r.get("rrid", "") or "").strip().upper()
            if rrid and rrid in rrid_map:
                mid, method = rrid_map[rrid], "rrid"

        if not mid:
            nm = _norm_alnum(r.get("cell_line_name", ""))
            if nm and nm in name_map:
                mid, method = name_map[nm], "stripped_name"

        mapped_ids.append(mid)
        methods.append(method)

    out = ext_df.copy()
    out["ModelID"] = mapped_ids
    out["map_method"] = methods
    return out[out["ModelID"] != ""].copy()


def classify_external_cohorts(
    auc_matrix: pd.DataFrame,
    model_df: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, list[str]]:
    """Build sarcoma/subtype/control cohorts reusing `preprocess.build_modality_cohort`.

    Guarantees identical NaN handling (missing lineage excluded from control), exclusion filters,
    patient deduplication order (lowest missing rate first), and subtype slugification.
    """
    if auc_matrix.empty or model_df.empty:
        return {"pan_sarcoma": [], "ewing_excluded": [], "control": []}

    info = build_modality_cohort(model_df, auc_matrix, config)
    all_subtypes: dict[str, dict[str, object]] = info["all_subtypes"]  # type: ignore[assignment]
    pan_ids = list(all_subtypes.get("pan_sarcoma", {}).get("model_ids", []))  # type: ignore[arg-type]
    ewing_set = set(all_subtypes.get("ewing_sarcoma", {}).get("model_ids", []))  # type: ignore[arg-type]
    out: dict[str, list[str]] = {
        "pan_sarcoma": sorted(pan_ids),
        "ewing_excluded": sorted([x for x in pan_ids if x not in ewing_set]),
        "control": sorted(info["control_ids"]),  # type: ignore[arg-type]
    }
    for slug, entry in all_subtypes.items():
        if slug == "pan_sarcoma":
            continue
        out[slug] = sorted(entry["model_ids"])  # type: ignore[arg-type]
    return out


def _aggregate_auc_matrix(mapped_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Return (auc_matrix[ModelID x drug_name], ic50_matrix[ModelID x drug_name], drug_name -> source_drug_name)."""
    if mapped_df.empty:
        return pd.DataFrame(), pd.DataFrame(), {}
    agg = (
        mapped_df.groupby(["ModelID", "drug_name"], as_index=False)
        .agg(auc=("auc", "median"), ic50_uM=("ic50_uM", "median"))
    )
    auc_mat = agg.pivot(index="ModelID", columns="drug_name", values="auc")
    ic50_mat = agg.pivot(index="ModelID", columns="drug_name", values="ic50_uM")
    src_map = (
        mapped_df.groupby("drug_name")["source_drug_name"]
        .agg(lambda s: str(s.value_counts().index[0]))
        .to_dict()
    )
    return auc_mat, ic50_mat, src_map


def _compute_prism_presence(
    prism_matrix: pd.DataFrame,
    prism_meta: pd.DataFrame,
    model_df: pd.DataFrame | None = None,
) -> tuple[set[str], set[str], dict[str, set[str]], bool, bool]:
    """Return (measured_ids, overlap_ref_ids, per_drug_ref_ids, has_line_ref, has_drug_ref).

    Uses pre-deduplication PRISM measured rows (>=1 non-NaN value) and, when `PatientID` is
    available in `model_df`, expands overlap reference sets to sibling cell lines from the same
    patient so biologically non-independent lines are never labeled non-PRISM independent.
    """
    measured_ids: set[str] = set()
    if not prism_matrix.empty:
        num_mat = prism_matrix.apply(pd.to_numeric, errors="coerce")
        has_meas = num_mat.notna().any(axis=1)
        measured_ids = {
            str(x).strip()
            for x in prism_matrix.index[has_meas]
            if str(x).strip() and str(x).strip().lower() not in {"nan", "none"}
        }
    has_line_ref = bool(measured_ids)

    model_to_pid: dict[str, str] = {}
    pid_to_models: dict[str, set[str]] = {}
    if model_df is not None and not model_df.empty and {"ModelID", "PatientID"}.issubset(model_df.columns):
        for mid_raw, pid_raw in zip(model_df["ModelID"], model_df["PatientID"]):
            if pd.isna(mid_raw) or pd.isna(pid_raw):
                continue
            mid = str(mid_raw).strip()
            pid = str(pid_raw).strip()
            if not mid or not pid or pid.lower() in {"nan", "none"}:
                continue
            model_to_pid[mid] = pid
            pid_to_models.setdefault(pid, set()).add(mid)

    def _expand_by_patient(ids: set[str]) -> set[str]:
        if not pid_to_models:
            return set(ids)
        expanded = set(ids)
        for mid in ids:
            pid = model_to_pid.get(mid)
            if pid:
                expanded.update(pid_to_models.get(pid, set()))
        return expanded

    any_ids = _expand_by_patient(measured_ids)
    has_drug_ref = bool(
        has_line_ref
        and not prism_meta.empty
        and {"compound_key", "drug_name"}.issubset(prism_meta.columns)
    )
    per_drug: dict[str, set[str]] = {}
    if has_drug_ref:
        for ck, dname in zip(prism_meta["compound_key"], prism_meta["drug_name"]):
            cks = str(ck)
            if cks not in prism_matrix.columns:
                continue
            canon = _canonical_drug_name(dname)
            if not canon:
                continue
            col_num = pd.to_numeric(prism_matrix[cks], errors="coerce")
            nn = {
                str(x).strip()
                for x in col_num.dropna().index
                if str(x).strip() and str(x).strip().lower() not in {"nan", "none"}
            }
            if nn:
                per_drug.setdefault(canon, set()).update(_expand_by_patient(nn))
    return measured_ids, any_ids, per_drug, has_line_ref, has_drug_ref


def evaluate_external_dataset(
    dataset_label: str,
    auc_mat: pd.DataFrame,
    ic50_mat: pd.DataFrame,
    src_map: dict[str, str],
    cohorts: dict[str, list[str]],
    target_drugs: Sequence[str],
    drug_groups: dict[str, str],
    eval_cohorts: Sequence[str],
    covariates_df: pd.DataFrame,
    config: PipelineConfig,
    prism_any_ids: set[str],
    prism_per_drug: dict[str, set[str]],
    crispr_gpx4: pd.Series | None = None,
    crispr_seleno: pd.Series | None = None,
    *,
    has_prism_reference: bool = True,
    has_prism_drug_reference: bool | None = None,
    include_subtype_means: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate external drug sensitivity matrix with strict PRISM overlap / non-PRISM split."""
    has_line_ref = bool(has_prism_reference)
    has_drug_ref = has_line_ref and bool(
        has_line_ref if has_prism_drug_reference is None else has_prism_drug_reference
    )
    ext_cfg = config.statistics.external_validation
    min_s = ext_cfg.min_samples_sarcoma
    min_c = ext_cfg.min_samples_control
    ctrl_ids = [m for m in cohorts.get("control", []) if m in auc_mat.index]

    ov_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []

    use_prolif = (
        not covariates_df.empty
        and "proliferation_score" in covariates_df.columns
        and bool(covariates_df["proliferation_score"].notna().sum() >= 3)
    )

    # Deduplicate canonical target drugs preserving order
    seen_drugs: set[str] = set()
    canon_targets: list[str] = []
    for d in target_drugs:
        cn = _canonical_drug_name(d)
        if cn and cn not in seen_drugs:
            canon_targets.append(cn)
            seen_drugs.add(cn)

    for cohort in eval_cohorts:
        is_indep_cohort = cohort.endswith("_non_prism_independent")
        is_overlap_cohort = cohort.endswith("_prism_overlap")
        is_split_cohort = is_indep_cohort or is_overlap_cohort
        if is_indep_cohort:
            base_cohort = cohort.replace("_non_prism_independent", "")
        elif is_overlap_cohort:
            base_cohort = cohort.replace("_prism_overlap", "")
        else:
            base_cohort = cohort
        base_ids = [m for m in cohorts.get(base_cohort, []) if m in auc_mat.index]

        for drug in canon_targets:
            present = drug in auc_mat.columns
            if not present:
                if not is_split_cohort and cohort in {"pan_sarcoma", "ewing_sarcoma"}:
                    ov_rows.append(
                        {
                            "dataset": dataset_label,
                            "cohort": cohort,
                            "drug_name": drug,
                            "status": "not_in_dataset",
                            "n_external_sarcoma": 0,
                            "n_prism_overlap_any": 0 if has_line_ref else np.nan,
                            "n_prism_overlap_same_drug": 0 if has_drug_ref else np.nan,
                            "n_independent_non_prism_any": 0 if has_line_ref else np.nan,
                            "n_independent_non_prism_same_drug": 0 if has_drug_ref else np.nan,
                        }
                    )
                res_rows.append(
                    {
                        "dataset": dataset_label,
                        "cohort": cohort,
                        "drug_name": drug,
                        "source_drug_name": "",
                        "drug_group": drug_groups.get(drug, "spotlight"),
                        "status": "not_in_dataset",
                        "n_sarcoma": 0,
                        "n_control": len(ctrl_ids),
                    }
                )
                continue

            col_s = pd.to_numeric(auc_mat[drug], errors="coerce").dropna()
            base_tested = [m for m in base_ids if m in col_s.index]
            same_drug_prism = prism_per_drug.get(drug, set())

            if not is_split_cohort:
                s_ids = base_tested
                if has_line_ref:
                    ov_any = set(base_tested) & prism_any_ids
                    if has_drug_ref:
                        ov_same = set(base_tested) & same_drug_prism
                        ov_rows.append(
                            {
                                "dataset": dataset_label,
                                "cohort": cohort,
                                "drug_name": drug,
                                "status": "evaluated",
                                "n_external_sarcoma": int(len(base_tested)),
                                "n_prism_overlap_any": int(len(ov_any)),
                                "n_prism_overlap_same_drug": int(len(ov_same)),
                                "n_independent_non_prism_any": int(len(base_tested) - len(ov_any)),
                                "n_independent_non_prism_same_drug": int(len(base_tested) - len(ov_same)),
                            }
                        )
                    else:
                        ov_rows.append(
                            {
                                "dataset": dataset_label,
                                "cohort": cohort,
                                "drug_name": drug,
                                "status": "evaluated_prism_meta_missing",
                                "n_external_sarcoma": int(len(base_tested)),
                                "n_prism_overlap_any": int(len(ov_any)),
                                "n_prism_overlap_same_drug": np.nan,
                                "n_independent_non_prism_any": int(len(base_tested) - len(ov_any)),
                                "n_independent_non_prism_same_drug": np.nan,
                            }
                        )
                else:
                    ov_rows.append(
                        {
                            "dataset": dataset_label,
                            "cohort": cohort,
                            "drug_name": drug,
                            "status": "prism_reference_missing",
                            "n_external_sarcoma": int(len(base_tested)),
                            "n_prism_overlap_any": np.nan,
                            "n_prism_overlap_same_drug": np.nan,
                            "n_independent_non_prism_any": np.nan,
                            "n_independent_non_prism_same_drug": np.nan,
                        }
                    )
            else:
                if not has_line_ref:
                    res_rows.append(
                        {
                            "dataset": dataset_label,
                            "cohort": cohort,
                            "drug_name": drug,
                            "source_drug_name": src_map.get(drug, drug),
                            "drug_group": drug_groups.get(drug, "spotlight"),
                            "status": "prism_reference_missing",
                            "n_sarcoma": 0,
                            "n_control": len(ctrl_ids),
                        }
                    )
                    continue
                if is_overlap_cohort:
                    s_ids = [m for m in base_tested if m in prism_any_ids]
                else:
                    s_ids = [m for m in base_tested if m not in prism_any_ids]

            c_ids = [m for m in ctrl_ids if m in col_s.index]
            n_s, n_c = len(s_ids), len(c_ids)
            if n_s < min_s or n_c < min_c:
                res_rows.append(
                    {
                        "dataset": dataset_label,
                        "cohort": cohort,
                        "drug_name": drug,
                        "source_drug_name": src_map.get(drug, drug),
                        "drug_group": drug_groups.get(drug, "spotlight"),
                        "status": f"insufficient_samples (n_sarcoma={n_s}, n_control={n_c})",
                        "n_sarcoma": n_s,
                        "n_control": n_c,
                    }
                )
                continue

            sv = col_s.loc[s_ids].to_numpy(dtype=np.float64)
            cv = col_s.loc[c_ids].to_numpy(dtype=np.float64)
            diff, ci_lo, ci_hi, wp = _welch_diff_ci95(sv, cv)
            mwu_p = _safe_mwu(sv, cv)

            # HC3 confounder adjustment reusing existing pipeline engine.
            tb = tp = fb = fp = np.nan
            if not covariates_df.empty:
                hc3_df = compute_confounder_stats_for_matrix(
                    auc_mat[[drug]],
                    s_ids,
                    c_ids,
                    covariates_df,
                    config,
                    use_proliferation=use_prolif,
                )
                if not hc3_df.empty:
                    hr = hc3_df.iloc[0]
                    tb = float(hr["tech_adj_beta"]) if pd.notna(hr.get("tech_adj_beta")) else np.nan
                    tp = float(hr["tech_adj_p"]) if pd.notna(hr.get("tech_adj_p")) else np.nan
                    fb = float(hr["full_adj_beta"]) if pd.notna(hr.get("full_adj_beta")) else np.nan
                    fp = float(hr["full_adj_p"]) if pd.notna(hr.get("full_adj_p")) else np.nan

            s_ic_med = c_ic_med = fold_sel = np.nan
            if drug in ic50_mat.columns:
                ic_s = pd.to_numeric(ic50_mat.loc[s_ids, drug], errors="coerce").dropna().to_numpy(dtype=float)
                ic_c = pd.to_numeric(ic50_mat.loc[c_ids, drug], errors="coerce").dropna().to_numpy(dtype=float)
                ic_s = ic_s[np.isfinite(ic_s) & (ic_s > 0)]
                ic_c = ic_c[np.isfinite(ic_c) & (ic_c > 0)]
                if ic_s.size > 0:
                    s_ic_med = float(np.median(ic_s))
                if ic_c.size > 0:
                    c_ic_med = float(np.median(ic_c))
                if np.isfinite(s_ic_med) and s_ic_med > 0 and np.isfinite(c_ic_med):
                    fold_sel = float(c_ic_med / s_ic_med)

            rec: dict[str, Any] = {
                "dataset": dataset_label,
                "cohort": cohort,
                "drug_name": drug,
                "source_drug_name": src_map.get(drug, drug),
                "drug_group": drug_groups.get(drug, "spotlight"),
                "status": "evaluated",
                "n_sarcoma": int(n_s),
                "n_control": int(n_c),
                "sarcoma_mean_auc": float(np.mean(sv)),
                "control_mean_auc": float(np.mean(cv)),
                "mean_diff_auc": diff,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "welch_p": wp,
                "mwu_p": mwu_p,
                "panel_bh_fdr_welch": np.nan,
                "tech_adj_beta": tb,
                "tech_adj_p": tp,
                "full_adj_beta": fb,
                "full_adj_p": fp,
                "panel_bh_fdr_hc3_full": np.nan,
                "fdr_scope": "",
                "sarcoma_median_ic50_uM": s_ic_med,
                "control_median_ic50_uM": c_ic_med,
                "ic50_fold_selectivity": fold_sel,
            }

            if include_subtype_means:
                s_id_set = set(s_ids)
                for slug, out_col in _SUBTYPE_SLUG_TO_COL:
                    m_sub = [x for x in cohorts.get(slug, []) if x in s_id_set and x in col_s.index]
                    rec[out_col] = float(col_s.loc[m_sub].mean()) if m_sub else np.nan
                if cohort == "pan_sarcoma":
                    if crispr_gpx4 is not None:
                        shared = [x for x in s_ids if x in crispr_gpx4.index]
                        gn, gr, gp = _safe_spearman(
                            col_s.loc[shared].to_numpy(dtype=float),
                            crispr_gpx4.loc[shared].to_numpy(dtype=float),
                        )
                        rec["crispr_gpx4_n"], rec["crispr_gpx4_rho"], rec["crispr_gpx4_p"] = gn, gr, gp
                    if crispr_seleno is not None:
                        shared = [x for x in s_ids if x in crispr_seleno.index]
                        sn, sr, sp = _safe_spearman(
                            col_s.loc[shared].to_numpy(dtype=float),
                            crispr_seleno.loc[shared].to_numpy(dtype=float),
                        )
                        rec["crispr_seleno_n"], rec["crispr_seleno_rho"], rec["crispr_seleno_p"] = sn, sr, sp

            res_rows.append(rec)

    res_df = pd.DataFrame(res_rows)
    ov_df = pd.DataFrame(ov_rows, columns=OVERLAP_COLS)

    # Apply targeted-panel BH-FDR separately within each cohort.
    if not res_df.empty:
        for cohort in res_df["cohort"].unique():
            mask = (res_df["cohort"] == cohort) & (res_df["status"] == "evaluated")
            k = int(mask.sum())
            if k == 0:
                continue
            res_df.loc[mask, "panel_bh_fdr_welch"] = _bh_adjust(res_df.loc[mask, "welch_p"].to_numpy(dtype=float))
            res_df.loc[mask, "panel_bh_fdr_hc3_full"] = _bh_adjust(res_df.loc[mask, "full_adj_p"].to_numpy(dtype=float))
            res_df.loc[mask, "fdr_scope"] = f"targeted_panel_BH_FDR ({dataset_label}:{cohort}, k={k})"

    return res_df, ov_df


def plot_external_validation_summary(
    ctrp_df: pd.DataFrame,
    gdsc_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a clean 2-panel summary figure for CTRP v2 GPX4 inhibitors and GDSC drugs."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # Panel A: CTRP v2 direct GPX4/ferroptosis & spotlight AUC diff (Pan vs Ewing-excluded vs Non-PRISM)
    ax_a = axes[0]
    ctrp_ev = (
        ctrp_df[
            (ctrp_df["status"] == "evaluated")
            & (ctrp_df["cohort"].isin(["pan_sarcoma", "ewing_excluded", "pan_sarcoma_non_prism_independent"]))
        ].copy()
        if not ctrp_df.empty
        else pd.DataFrame()
    )
    if ctrp_ev.empty:
        ax_a.text(0.5, 0.5, "No evaluated CTRP v2 data", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_axis_off()
    else:
        gpx4_pref = ["RSL3", "ML210", "ML162", "ERASTIN", "FLUVASTATIN", "TOPOTECAN", "METHOTREXATE", "OLAPARIB"]
        drugs_a = [d for d in gpx4_pref if d in set(ctrp_ev["drug_name"])]
        for d in sorted(set(ctrp_ev["drug_name"])):
            if d not in drugs_a:
                drugs_a.append(d)
        y_base = np.arange(len(drugs_a), dtype=float)
        cohort_specs = [
            ("pan_sarcoma", -0.22, "#d62728", "o", "Pan-Sarcoma (all)"),
            ("ewing_excluded", 0.0, "#1f77b4", "s", "Ewing-Excluded"),
            ("pan_sarcoma_non_prism_independent", 0.22, "#2ca02c", "^", "Non-PRISM Indep."),
        ]
        for c_name, offset, color, marker, label in cohort_specs:
            sub = ctrp_ev[ctrp_ev["cohort"] == c_name].set_index("drug_name")
            xs, ys, xerr_lo, xerr_hi = [], [], [], []
            for idx, d in enumerate(drugs_a):
                if d not in sub.index:
                    continue
                r = sub.loc[d]
                m = float(r["mean_diff_auc"])
                lo = float(r["ci95_low"]) if pd.notna(r.get("ci95_low")) else m
                hi = float(r["ci95_high"]) if pd.notna(r.get("ci95_high")) else m
                xs.append(m)
                ys.append(y_base[idx] + offset)
                xerr_lo.append(max(0.0, m - lo))
                xerr_hi.append(max(0.0, hi - m))
            if xs:
                ax_a.errorbar(
                    xs, ys, xerr=[xerr_lo, xerr_hi],
                    fmt=marker, color=color, ecolor=color, elinewidth=1.2, capsize=2.5,
                    markersize=6, label=label, linestyle="none",
                )
        ax_a.axvline(0.0, color="#555555", ls="--", lw=1.0)
        ax_a.set_yticks(y_base)
        ax_a.set_yticklabels(drugs_a, fontsize=9.5)
        ax_a.invert_yaxis()
        ax_a.set_xlabel("AUC Difference vs Control (lower = sarcoma more sensitive)", fontsize=9.5)
        ax_a.set_title("A. CTRP v2 Independent Validation (95% CI)\nDirect GPX4 Inhibitors & Overlap Drugs", fontsize=10.5, fontweight="bold")
        ax_a.grid(axis="x", alpha=0.25, ls=":")
        ax_a.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: GDSC2 / GDSC1 spotlight candidates (Ewing all vs Non-PRISM Indep.)
    ax_b = axes[1]
    gdsc_ev = (
        gdsc_df[
            (gdsc_df["status"] == "evaluated")
            & (gdsc_df["cohort"].isin(["ewing_sarcoma", "ewing_sarcoma_non_prism_independent", "pan_sarcoma"]))
        ].copy()
        if not gdsc_df.empty
        else pd.DataFrame()
    )
    if gdsc_ev.empty:
        ax_b.text(0.5, 0.5, "No evaluated GDSC data", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_axis_off()
    else:
        gdsc_ev["row_label"] = gdsc_ev["dataset"].astype(str) + ": " + gdsc_ev["drug_name"].astype(str)
        labels_b = sorted(gdsc_ev["row_label"].unique())
        y_base = np.arange(len(labels_b), dtype=float)
        cohort_specs_b = [
            ("ewing_sarcoma", -0.22, "#d62728", "o", "Ewing (all)"),
            ("ewing_sarcoma_non_prism_independent", 0.0, "#2ca02c", "^", "Ewing Non-PRISM"),
            ("pan_sarcoma", 0.22, "#6a51a3", "s", "Pan-Sarcoma (all)"),
        ]
        for c_name, offset, color, marker, label in cohort_specs_b:
            sub = gdsc_ev[gdsc_ev["cohort"] == c_name].set_index("row_label")
            xs, ys, xerr_lo, xerr_hi = [], [], [], []
            for idx, lbl in enumerate(labels_b):
                if lbl not in sub.index:
                    continue
                r = sub.loc[lbl]
                m = float(r["mean_diff_auc"])
                lo = float(r["ci95_low"]) if pd.notna(r.get("ci95_low")) else m
                hi = float(r["ci95_high"]) if pd.notna(r.get("ci95_high")) else m
                xs.append(m)
                ys.append(y_base[idx] + offset)
                xerr_lo.append(max(0.0, m - lo))
                xerr_hi.append(max(0.0, hi - m))
            if xs:
                ax_b.errorbar(
                    xs, ys, xerr=[xerr_lo, xerr_hi],
                    fmt=marker, color=color, ecolor=color, elinewidth=1.2, capsize=2.5,
                    markersize=6, label=label, linestyle="none",
                )
        ax_b.axvline(0.0, color="#555555", ls="--", lw=1.0)
        ax_b.set_yticks(y_base)
        ax_b.set_yticklabels(labels_b, fontsize=9.0)
        ax_b.invert_yaxis()
        ax_b.set_xlabel("AUC Difference vs Control (lower = sarcoma more sensitive)", fontsize=9.5)
        ax_b.set_title("B. GDSC2 / GDSC1 External Validation (95% CI)\nAll vs Strictly Non-PRISM Independent Lines", fontsize=10.5, fontweight="bold")
        ax_b.grid(axis="x", alpha=0.25, ls=":")
        ax_b.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analyze_external_validation(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Execute Phase 3A external validation across CTRP v2 and GDSC1/GDSC2."""
    base_dir = Path(base_dir).resolve()
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    ext_cfg = config.statistics.external_validation
    if not ext_cfg.enabled:
        return {"enabled": False}

    model_fn = config.data.files.model.filename
    model_df = _read_optional_csv(raw_dir / model_fn) if model_fn else pd.DataFrame()

    # Load pre-deduplication PRISM measurements & metadata for overlap/independence detection.
    prism_matrix = _read_optional_csv(proc_dir / "prism_matrix.csv")
    if not prism_matrix.empty:
        prism_matrix = prism_matrix.set_index(prism_matrix.columns[0])
        prism_matrix.index = prism_matrix.index.astype(str).str.strip()
    prism_meta = _read_optional_csv(proc_dir / "prism_meta.csv")
    (
        prism_measured_ids,
        prism_any_ids,
        prism_per_drug,
        has_prism_line_reference,
        has_prism_drug_reference,
    ) = _compute_prism_presence(prism_matrix, prism_meta, model_df)
    prism_reference_scope = (
        "pre_dedup_measured_model_and_patient_ids"
        if (not model_df.empty and {"ModelID", "PatientID"}.issubset(model_df.columns))
        else "pre_dedup_measured_model_ids"
    )
    if not has_prism_line_reference:
        logger.warning(
            "PRISM cell-line reference unavailable (missing or empty prism_matrix.csv); "
            "overlap/independence splits will be marked 'prism_reference_missing'."
        )
    elif not has_prism_drug_reference:
        logger.warning(
            "PRISM compound metadata unavailable (missing or invalid prism_meta.csv); "
            "cell-line overlap will still be evaluated, while same-drug overlap counts will be NaN "
            "('evaluated_prism_meta_missing')."
        )

    # Load CRISPR GPX4 & seleno_core_score for functional correlation in CTRP v2.
    crispr_matrix = _read_optional_csv(proc_dir / "crispr_matrix.csv")
    crispr_gpx4: pd.Series | None = None
    crispr_seleno: pd.Series | None = None
    if not crispr_matrix.empty:
        crispr_matrix = crispr_matrix.set_index(crispr_matrix.columns[0])
        crispr_matrix.index = crispr_matrix.index.astype(str).str.strip()
        sym_to_col: dict[str, str] = {}
        for col in crispr_matrix.columns:
            sym, _ = parse_gene_column(str(col))
            if sym and sym not in sym_to_col:
                sym_to_col[sym] = str(col)
        if "GPX4" in sym_to_col:
            crispr_gpx4 = pd.to_numeric(crispr_matrix[sym_to_col["GPX4"]], errors="coerce")
        sel_cols = [sym_to_col[g] for g in SELENO_CORE_GENES if g in sym_to_col]
        if len(sel_cols) >= 3:
            crispr_seleno = crispr_matrix[sel_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)

    # Build drug list & groups.
    gpx4_group = {_canonical_drug_name(d): "gpx4_ferroptosis" for d in ext_cfg.gpx4_ferroptosis_compounds}
    spot_group = {_canonical_drug_name(d): "repurposing_spotlight" for d in ext_cfg.repurposing_spotlight_drugs}
    drug_groups = {**spot_group, **gpx4_group}
    ctrp_targets = list(ext_cfg.gpx4_ferroptosis_compounds) + list(ext_cfg.repurposing_spotlight_drugs)
    gdsc_targets = list(ext_cfg.repurposing_spotlight_drugs) + list(ext_cfg.gpx4_ferroptosis_compounds)

    # Expression for proliferation score covariate.
    expr_fn = config.data.files.omics_expression.filename
    expr_sym = load_omics_gene_matrix(raw_dir / expr_fn) if (expr_fn and (raw_dir / expr_fn).exists()) else pd.DataFrame()

    def _build_covs(cohorts: dict[str, list[str]]) -> pd.DataFrame:
        all_ids = sorted(set(cohorts.get("pan_sarcoma", [])) | set(cohorts.get("control", [])))
        if model_df.empty or not all_ids:
            return pd.DataFrame()
        prolif = (
            compute_proliferation_score(expr_sym, all_ids, config.statistics.confounders.proliferation_genes)
            if not expr_sym.empty
            else None
        )
        return build_model_covariates(model_df, all_ids, prolif)

    audit_sources: dict[str, Any] = {}
    all_overlap_dfs: list[pd.DataFrame] = []

    # 1. CTRP v2
    ctrp_df = pd.DataFrame(columns=CTRP_OUT_COLS)
    ctrp_fn = config.data.files.ctrp_v2.filename
    if ctrp_fn and (raw_dir / ctrp_fn).exists():
        ctrp_path = raw_dir / ctrp_fn
        raw_ctrp, c_meta = load_ctrp_v2_table(ctrp_path)
        mapped_ctrp = map_external_to_depmap(raw_ctrp, model_df, mode="ctrp")
        c_meta["sha256"] = compute_sha256(ctrp_path)
        c_meta["n_mapped_models"] = int(mapped_ctrp["ModelID"].nunique()) if not mapped_ctrp.empty else 0
        auc_mat, ic50_mat, src_map = _aggregate_auc_matrix(mapped_ctrp)
        c_cohorts = classify_external_cohorts(auc_mat, model_df, config)
        c_meta["n_sarcoma_dedup"] = int(len(c_cohorts.get("pan_sarcoma", [])))
        c_meta["n_control_dedup"] = int(len(c_cohorts.get("control", [])))
        c_meta["n_sarcoma_non_prism"] = (
            int(len([x for x in c_cohorts.get("pan_sarcoma", []) if x not in prism_any_ids]))
            if has_prism_line_reference
            else None
        )
        ctrp_cov = _build_covs(c_cohorts)
        ctrp_df, ctrp_ov = evaluate_external_dataset(
            "CTRPv2",
            auc_mat,
            ic50_mat,
            src_map,
            c_cohorts,
            ctrp_targets,
            drug_groups,
            (
                "pan_sarcoma",
                "ewing_excluded",
                "pan_sarcoma_prism_overlap",
                "pan_sarcoma_non_prism_independent",
                "ewing_sarcoma",
                "osteosarcoma",
                "rhabdomyosarcoma",
                "synovial_sarcoma",
                "liposarcoma",
                "undifferentiated_pleomorphic_sarcoma_malignant",
            ),
            ctrp_cov,
            config,
            prism_any_ids,
            prism_per_drug,
            crispr_gpx4=crispr_gpx4,
            crispr_seleno=crispr_seleno,
            has_prism_reference=has_prism_line_reference,
            has_prism_drug_reference=has_prism_drug_reference,
            include_subtype_means=True,
        )
        for col in CTRP_OUT_COLS:
            if col not in ctrp_df.columns:
                ctrp_df[col] = np.nan
        ctrp_df = ctrp_df[CTRP_OUT_COLS]
        all_overlap_dfs.append(ctrp_ov)
        audit_sources["ctrp_v2"] = c_meta

    # 2. GDSC2 & GDSC1
    gdsc_parts: list[pd.DataFrame] = []
    for key, label, fspec in (
        ("gdsc2", "GDSC2", config.data.files.gdsc2),
        ("gdsc1", "GDSC1", config.data.files.gdsc1),
    ):
        if not fspec.filename or not (raw_dir / fspec.filename).exists():
            continue
        g_path = raw_dir / fspec.filename
        raw_g, g_meta = load_gdsc_table(g_path, label)
        mapped_g = map_external_to_depmap(raw_g, model_df, mode="gdsc")
        g_meta["sha256"] = compute_sha256(g_path)
        g_meta["n_mapped_models"] = int(mapped_g["ModelID"].nunique()) if not mapped_g.empty else 0
        auc_mat, ic50_mat, src_map = _aggregate_auc_matrix(mapped_g)
        g_cohorts = classify_external_cohorts(auc_mat, model_df, config)
        g_meta["n_sarcoma_dedup"] = int(len(g_cohorts.get("pan_sarcoma", [])))
        g_meta["n_control_dedup"] = int(len(g_cohorts.get("control", [])))
        g_meta["n_sarcoma_non_prism"] = (
            int(len([x for x in g_cohorts.get("pan_sarcoma", []) if x not in prism_any_ids]))
            if has_prism_line_reference
            else None
        )
        g_cov = _build_covs(g_cohorts)
        g_df, g_ov = evaluate_external_dataset(
            label,
            auc_mat,
            ic50_mat,
            src_map,
            g_cohorts,
            gdsc_targets,
            drug_groups,
            (
                "ewing_sarcoma",
                "ewing_sarcoma_prism_overlap",
                "ewing_sarcoma_non_prism_independent",
                "pan_sarcoma",
                "pan_sarcoma_prism_overlap",
                "pan_sarcoma_non_prism_independent",
            ),
            g_cov,
            config,
            prism_any_ids,
            prism_per_drug,
            has_prism_reference=has_prism_line_reference,
            has_prism_drug_reference=has_prism_drug_reference,
            include_subtype_means=False,
        )
        for col in GDSC_OUT_COLS:
            if col not in g_df.columns:
                g_df[col] = np.nan
        gdsc_parts.append(g_df[GDSC_OUT_COLS])
        all_overlap_dfs.append(g_ov)
        audit_sources[key] = g_meta

    gdsc_df = pd.concat(gdsc_parts, ignore_index=True) if gdsc_parts else pd.DataFrame(columns=GDSC_OUT_COLS)
    overlap_df = (
        pd.concat(all_overlap_dfs, ignore_index=True)
        if all_overlap_dfs
        else pd.DataFrame(columns=OVERLAP_COLS)
    )

    ctrp_out = results_dir / "external_ctrp_gpx4_validation.csv"
    gdsc_out = results_dir / "external_gdsc_drug_validation.csv"
    ov_out = results_dir / "external_cell_line_overlap.csv"
    plot_out = results_dir / "external_validation_summary.png"

    ctrp_df.to_csv(ctrp_out, index=False)
    gdsc_df.to_csv(gdsc_out, index=False)
    overlap_df.to_csv(ov_out, index=False)
    plot_external_validation_summary(ctrp_df, gdsc_df, plot_out)

    audit: dict[str, Any] = {
        "enabled": True,
        "has_prism_reference": has_prism_line_reference,
        "has_prism_line_reference": has_prism_line_reference,
        "has_prism_drug_reference": has_prism_drug_reference,
        "prism_reference_scope": prism_reference_scope,
        "n_prism_measured_models": int(len(prism_measured_ids)),
        "n_prism_overlap_reference_models": int(len(prism_any_ids)),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": audit_sources,
        "n_ctrp_rows": int(len(ctrp_df)),
        "n_gdsc_rows": int(len(gdsc_df)),
        "n_overlap_rows": int(len(overlap_df)),
        "output_files": {
            "ctrp_validation": ctrp_out.name,
            "gdsc_validation": gdsc_out.name,
            "cell_line_overlap": ov_out.name,
            "summary_plot": plot_out.name,
        },
    }
    audit_path = proc_dir / "external_val_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "External validation complete: ctrp=%d, gdsc=%d, overlap=%d",
        audit["n_ctrp_rows"],
        audit["n_gdsc_rows"],
        audit["n_overlap_rows"],
    )
    return audit
