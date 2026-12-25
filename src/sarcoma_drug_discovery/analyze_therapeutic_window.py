"""Pillar 1: GTEx v10 + HPA Normal Tissue Therapeutic Window & ADC/CAR-T Surfaceome Discovery."""

from __future__ import annotations

import gzip
import json
import logging
import math
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from sarcoma_drug_discovery.analyze_patient_cohort import (
    TME_PROXY_SIGNATURES,
    _find_member_in_tar,
    _harmonize_subtype,
    _is_normal_sample,
    _is_primary_sample,
    _read_cbioportal_tsv,
    _spearman_fisher_ci95,
)
from sarcoma_drug_discovery.analyze_pediatric_cohort import (
    QC_EXCLUDED_OS_MODEL_IDS,
    _is_normal_pediatric_sample,
    _is_primary_pediatric_sample,
)
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import (
    compute_sha256,
    download_cbioportal_study_tarball,
)
from sarcoma_drug_discovery.preprocess import (
    _deduplicate_models,
    load_common_essentials,
    parse_gene_column,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Reference Definitions
# ---------------------------------------------------------------------------

DEFAULT_GTEX_FILENAME = "GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz"
DEFAULT_HPA_PROTEINATLAS_FILENAME = "proteinatlas.tsv.zip"
DEFAULT_HPA_NORMAL_IHC_FILENAME = "normal_ihc_data.tsv.zip"
DEFAULT_HPA_SUBCELLULAR_FILENAME = "subcellular_location.tsv.zip"
DEFAULT_TCGA_SURFACEOME_FILENAME = "sarc_tcga_surfaceome.tar.gz"
DEFAULT_TARGET_OS_SURFACEOME_FILENAME = "os_target_surfaceome.tar.gz"

TCGA_SARC_STUDY_API_URL = "https://www.cbioportal.org/api/studies/sarc_tcga_pan_can_atlas_2018"
TARGET_OS_STUDY_API_URL = "https://www.cbioportal.org/api/studies/os_target_gdc"

KEY_SARCOMA_DEPENDENCIES: tuple[str, ...] = (
    "GPX4",
    "PSTK",
    "SEPSECS",
    "FXN",
    "TXNRD1",
    "GLRX3",
    "ZEB2",
    "EMC2",
    "MMGT1",
    "FLI1",
    "PAX3",
    "FOXO1",
    "MDM2",
    "CDK4",
)

CLINICAL_POSITIVE_CONTROLS: tuple[str, ...] = (
    "CD276",
    "LRRC15",
    "CD248",
    "FZD10",
    "FGFR4",
    "CD99",
    "IL1RAP",
    "B4GALNT1",
    "GPC2",
    "GPC3",
    "IGF1R",
    "ROR1",
    "ROR2",
    "ERBB2",
    "DLL3",
    "FAP",
    "CSPG4",
    "MCAM",
    "AXL",
    "MET",
    "PDGFRA",
    "SLC7A11",
    "TFRC",
)

# GTEx v10 vital organ columns grouped by organ system (23 bulk columns).
GTEX_VITAL_ORGAN_GROUPS: dict[str, tuple[str, ...]] = {
    "Heart": (
        "Heart_Left_Ventricle",
        "Heart_Atrial_Appendage",
    ),
    "Brain": (
        "Brain_Amygdala",
        "Brain_Anterior_cingulate_cortex_BA24",
        "Brain_Caudate_basal_ganglia",
        "Brain_Cerebellar_Hemisphere",
        "Brain_Cerebellum",
        "Brain_Cortex",
        "Brain_Frontal_Cortex_BA9",
        "Brain_Hippocampus",
        "Brain_Hypothalamus",
        "Brain_Nucleus_accumbens_basal_ganglia",
        "Brain_Putamen_basal_ganglia",
        "Brain_Spinal_cord_cervical_c-1",
        "Brain_Substantia_nigra",
    ),
    "Kidney": (
        "Kidney_Cortex",
        "Kidney_Medulla",
    ),
    "Liver": ("Liver",),
    "Lung": ("Lung",),
    "Whole_Blood": ("Whole_Blood",),
    "Spleen": ("Spleen",),
    "Nerve_Tibial": ("Nerve_Tibial",),
    "Pancreas": ("Pancreas",),
}

GTEX_VITAL_COLUMNS: tuple[str, ...] = tuple(
    col for cols in GTEX_VITAL_ORGAN_GROUPS.values() for col in cols
)

# GTEx v10 cell-type-resolved vital sub-compartments (tracked transparently as supplementary columns).
GTEX_V10_CELLTYPE_VITAL_COLS: dict[str, str] = {
    "gtex_liver_hepatocyte_tpm": "Liver_Hepatocyte",
    "gtex_liver_mixed_cell_tpm": "Liver_Mixed_Cell",
    "gtex_liver_portal_tract_tpm": "Liver_Portal_Tract",
    "gtex_pancreas_acini_tpm": "Pancreas_Acini",
    "gtex_pancreas_islets_tpm": "Pancreas_Islets",
    "gtex_pancreas_mixed_cell_tpm": "Pancreas_Mixed_Cell",
}

# Cultured cell lines excluded from non-vital normal-tissue max calculations.
GTEX_EXCLUDED_CELL_LINE_COLS: tuple[str, ...] = (
    "Cells_Cultured_fibroblasts",
    "Cells_EBV-transformed_lymphocytes",
)

# GI / Skin / Mucosa columns tracked separately for on-target mucosal/cutaneous toxicity awareness.
GTEX_GI_SKIN_PREFIXES: tuple[str, ...] = (
    "Colon_",
    "Small_Intestine_",
    "Stomach",
    "Esophagus_",
    "Skin_",
)

# HPA normal IHC tissue names mapped to vital organ systems.
# Note: Bone marrow serves as the hematologic proxy for Whole Blood; peripheral Nerve_Tibial is absent in HPA IHC.
HPA_VITAL_ORGAN_MAP: dict[str, str] = {
    "Heart muscle": "Heart",
    "Cerebral cortex": "Brain",
    "Cerebellum": "Brain",
    "Caudate": "Brain",
    "Hippocampus": "Brain",
    "Hypothalamus": "Brain",
    "Substantia nigra": "Brain",
    "Dorsal raphe": "Brain",
    "Choroid plexus": "Brain",
    "Kidney": "Kidney",
    "Liver": "Liver",
    "Lung": "Lung",
    "Bone marrow": "Bone_marrow_proxy",
    "Spleen": "Spleen",
    "Pancreas": "Pancreas",
}

HPA_RELIABILITY_ORDER: dict[str, int] = {
    "Enhanced": 4,
    "Supported": 3,
    "Approved": 2,
    "Uncertain": 1,
}

HPA_HIGH_CONFIDENCE_TIERS: frozenset[str] = frozenset({"Enhanced", "Supported", "Approved"})
HPA_STRICT_HIGH_CONFIDENCE_TIERS: frozenset[str] = frozenset({"Enhanced", "Supported"})
REQUIRED_CORE_IHC_ORGANS: frozenset[str] = frozenset({"Heart", "Brain", "Kidney", "Liver", "Lung"})
MIN_IHC_ORGANS_FOR_FAVORABLE = 6
HPA_LOCATION_RELIABILITY_COLS: tuple[str, ...] = ("Enhanced", "Supported", "Approved", "Uncertain")

# Mapping from TCGA-SARC harmonized subtype to DepMap expression subtype column key.
TCGA_TO_DEPMAP_SUBTYPE: dict[str, str] = {
    "LMS": "LMS",
    "DDLPS": "DDLPS",
    "UPS": "UPS",
    "SS": "SS",
    "MPNST": "MPNST",
    "MFS": "pan_sarcoma_proxy_for_MFS",
}

SPECIAL_LITERATURE_EPITOPE_NOTES: dict[str, str] = {
    "PRAME": (
        "HPA Protein class marks PRAME as noncanonical/intracellular (Predicted intracellular proteins; "
        "not predicted membrane). Note: an extracellular epitope report exists in literature (PubMed 29029482), "
        "alongside peptide-HLA (TCR-mimic/TCR-T) targeting — NOT a validated ADC/CAR-T target without independent "
        "extracellular-domain topology and epitope-accessibility verification."
    ),
    "CEP55": (
        "HPA subcellular Plasma membrane annotation is 'Uncertain' only and Protein class is "
        "Predicted intracellular proteins; excluded from canonical antibody/CAR-T candidates."
    ),
    "SOX11": (
        "HPA subcellular Plasma membrane annotation is 'Uncertain' only (Main location: Nucleoplasm) "
        "and Protein class is Predicted intracellular proteins / Transcription factors; excluded from "
        "canonical antibody/CAR-T candidates."
    ),
    "RAPSN": (
        "HPA Protein class is Predicted intracellular proteins (cytoplasmic neuromuscular scaffold); "
        "excluded from canonical antibody/CAR-T candidates."
    ),
    "HMMR": (
        "HPA Protein class is Predicted intracellular proteins (CD marker annotation present, "
        "but lacking Plasma membrane localization and predicted membrane protein class); excluded "
        "from canonical antibody/CAR-T candidates."
    ),
}

HPA_IHC_LEVEL_RANK: dict[str, int] = {
    "Not detected": 0,
    "Low": 1,
    "Medium": 2,
    "Ascending": 2,
    "Descending": 2,
    "High": 3,
}

# Transparent, decomposable therapeutic window thresholds.
RNA_HIGH_MAX_TPM = 20.0
RNA_HIGH_MEDIAN_TPM = 10.0
RNA_MOD_MAX_TPM = 5.0
RNA_MOD_MEDIAN_TPM = 2.0

# Surfaceome tumor expression & compartment classification thresholds.
PURE_TUMOR_EXPR_TPM_THR = 5.0
PURE_TUMOR_EXPR_LOG2P1_THR = float(np.log2(PURE_TUMOR_EXPR_TPM_THR + 1.0))
PURE_TUMOR_LOW_TPM_THR = 2.0
PURE_TUMOR_LOW_LOG2P1_THR = float(np.log2(PURE_TUMOR_LOW_TPM_THR + 1.0))
COMPARTMENT_CAF_RHO_THR = 0.45
COMPARTMENT_CAF_HIGH_RHO_THR = 0.50
COMPARTMENT_IMMUNE_RHO_THR = 0.45
COMPARTMENT_IMMUNE_HIGH_RHO_THR = 0.50
COMPARTMENT_DIFF_MARGIN = 0.10
COMPARTMENT_TUMOR_INTRINSIC_MAX_RHO = 0.40

DEPMAP_SUBTYPE_ORDER: tuple[str, ...] = (
    "Ewing",
    "OS",
    "RMS",
    "LMS",
    "DDLPS",
    "UPS",
    "SS",
    "MPNST",
)

# TME signatures used for compartment classification in patient tumors.
SURFACEOME_TME_SIGNATURES: dict[str, tuple[str, ...]] = {
    "stromal_caf_ecm": tuple(TME_PROXY_SIGNATURES["stromal_caf_ecm"]),
    "immune_composite": tuple(TME_PROXY_SIGNATURES["immune_composite"]),
}

_CROSS_PLATFORM_RULE = (
    "Strict cross-platform rule: Raw TCGA-SARC RSEM values (`rna_seq_v2_mrna`) are NEVER subtracted "
    "from GTEx v10 TPM values. Only matched pseudocount expression ratios `log2_tpm_p1_diff` "
    "(`log2(TPM_tumor + 1) - log2(TPM_normal + 1)`, NOT formal differential-expression fold changes) "
    "are computed for TARGET-OS (`mrna_seq_tpm`) vs GTEx v10 TPM and DepMap "
    "(`OmicsExpressionProteinCodingGenesTPMLogp1`) vs GTEx v10 TPM. TCGA-SARC assessment uses strictly "
    "within-TCGA-SARC subtype enrichment (`subtype_median - cohort_median`) and prevalence "
    "(`% > cohort median / Q75`)."
)

_MISSING_IHC_RULE = (
    "Missing, unmeasured, or partial HPA normal IHC is NEVER treated as safe/`Not detected`. "
    "Genes lacking measured vital-organ IHC receive `hpa_vital_max_level='missing'`, "
    "`hpa_vital_max_reliability='unmeasured'`, `ihc_risk_flag='unmeasured'`, and cannot "
    "be classified as `Favorable` (minimum tier is `Moderate_Caution`). Genes with partial IHC "
    f"coverage (<{MIN_IHC_ORGANS_FOR_FAVORABLE} vital organs or missing any core organ in "
    f"{sorted(REQUIRED_CORE_IHC_ORGANS)}) receive `partial_ihc_coverage=True` and are capped at "
    "`Moderate_Caution`. A stricter tier (`therapeutic_window_tier_strict_ihc`) excludes `Approved` "
    "and counts only `Enhanced`/`Supported` as high-confidence IHC."
)

_BIOLOGICAL_CAVEAT_FXN = (
    "Note: Low baseline bulk RNA does not guarantee clinical safety. "
    "For example, FXN shows modest bulk GTEx RNA (~3 TPM max), yet biallelic FXN deficiency "
    "causes Friedreich's ataxia (cardiomyopathy and neurodegeneration) under chronic depletion."
)

# ---------------------------------------------------------------------------
# Helpers for Strict JSON & Finite CSVs
# ---------------------------------------------------------------------------


def _sanitize_finite_df(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-inf with NaN in all numeric columns so CSV outputs contain zero inf."""
    if df.empty:
        return df
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        arr = out[num_cols].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        out[num_cols] = arr
    return out


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats to strict RFC 8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if obj is None:
        return None
    if pd.isna(obj):
        return None
    return obj


def _write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _json_sanitize(payload)
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _resolve_raw_filename(config: PipelineConfig, attr: str, default: str) -> str:
    spec = getattr(config.data.files, attr, None)
    fn = getattr(spec, "filename", None) if spec is not None else None
    return str(fn).strip() if fn else default


def _log2p1(x: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.where(np.isfinite(arr) & (arr >= 0.0), np.log2(arr + 1.0), np.nan)
    return float(out) if np.ndim(x) == 0 else out


# ---------------------------------------------------------------------------
# Data Loaders (GTEx v10, HPA, DepMap, cBioPortal Tarballs)
# ---------------------------------------------------------------------------


def parse_gtex_gct(path: Path) -> pd.DataFrame:
    """Parse a GTEx GCT v1.2 median TPM file (.gct.gz or .gct) into a gene-symbol-indexed DataFrame.

    When duplicate HUGO symbols exist across Ensembl IDs (e.g., PAR_Y loci or aliases),
    takes the conservative row-wise maximum TPM per tissue so normal-organ expression risk
    is never underestimated.
    """
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        version = fh.readline().strip()
        if not version.startswith("#1."):
            raise ValueError(f"Unexpected GCT version header in {path.name}: {version!r}")
        dims_line = fh.readline().strip()
        dims_parts = dims_line.split("\t")
        if len(dims_parts) != 2:
            raise ValueError(f"Unexpected GCT dimensions line in {path.name}: {dims_line!r}")
        df = pd.read_csv(fh, sep="\t", low_memory=False)

    if "Description" not in df.columns:
        raise ValueError(f"GTEx GCT {path.name} missing required 'Description' column.")

    id_cols = [c for c in ("Name", "Description") if c in df.columns]
    tissue_cols = [c for c in df.columns if c not in id_cols]
    for col in tissue_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["gene_symbol"] = df["Description"].fillna("").astype(str).str.strip().str.upper()
    df = df[df["gene_symbol"] != ""].copy()

    # Conservative aggregation across duplicate gene symbols (max per tissue).
    if df["gene_symbol"].duplicated().any():
        agg = df.groupby("gene_symbol", sort=True)[tissue_cols].max()
    else:
        agg = df.set_index("gene_symbol")[tissue_cols].sort_index()
    agg.index.name = "gene_symbol"
    return agg


def summarize_gtex_tissues(gtex_df: pd.DataFrame) -> pd.DataFrame:
    """Compute vital-organ and non-vital normal-tissue TPM summaries per gene."""
    avail_cols = set(gtex_df.columns)
    present_vital = [c for c in GTEX_VITAL_COLUMNS if c in avail_cols]
    if not present_vital:
        raise ValueError("GTEx DataFrame contains none of the expected vital-organ columns.")

    excluded = set(present_vital) | set(GTEX_EXCLUDED_CELL_LINE_COLS) | set(GTEX_V10_CELLTYPE_VITAL_COLS.values())
    nonvital_cols = [c for c in gtex_df.columns if c not in excluded]
    gi_skin_cols = [
        c for c in nonvital_cols if any(c.startswith(pfx) for pfx in GTEX_GI_SKIN_PREFIXES)
    ]

    vital_mat = gtex_df[present_vital]
    out = pd.DataFrame(index=gtex_df.index)
    out["vital_max_tpm"] = vital_mat.max(axis=1, skipna=True)
    # Safe idxmax avoiding all-NaN FutureWarning.
    all_na = vital_mat.isna().all(axis=1)
    max_org = pd.Series("missing", index=gtex_df.index, dtype=object)
    if (~all_na).any():
        max_org.loc[~all_na] = vital_mat.loc[~all_na].idxmax(axis=1)
    out["vital_max_organ"] = max_org
    out["vital_median_tpm"] = vital_mat.median(axis=1, skipna=True)
    out["vital_mean_tpm"] = vital_mat.mean(axis=1, skipna=True)
    out["gtex_vital_organs_tpm_ge_10"] = (vital_mat >= 10.0).sum(axis=1).astype(int)
    out["gtex_vital_organs_tpm_ge_20"] = (vital_mat >= 20.0).sum(axis=1).astype(int)

    # Organ-system level columns.
    for organ_name, cols in GTEX_VITAL_ORGAN_GROUPS.items():
        present = [c for c in cols if c in avail_cols]
        col_key = f"gtex_{organ_name.lower()}_max_tpm" if len(cols) > 1 else f"gtex_{organ_name.lower()}_tpm"
        if present:
            out[col_key] = gtex_df[present].max(axis=1, skipna=True)
        else:
            out[col_key] = np.nan

    # GTEx v10 cell-type-specific vital sub-compartments.
    for out_col, gtex_col in GTEX_V10_CELLTYPE_VITAL_COLS.items():
        out[out_col] = gtex_df[gtex_col] if gtex_col in avail_cols else np.nan

    if nonvital_cols:
        nv_mat = gtex_df[nonvital_cols]
        out["nonvital_max_tpm"] = nv_mat.max(axis=1, skipna=True)
        nv_all_na = nv_mat.isna().all(axis=1)
        nv_org = pd.Series("missing", index=gtex_df.index, dtype=object)
        if (~nv_all_na).any():
            nv_org.loc[~nv_all_na] = nv_mat.loc[~nv_all_na].idxmax(axis=1)
        out["nonvital_max_organ"] = nv_org
    else:
        out["nonvital_max_tpm"] = np.nan
        out["nonvital_max_organ"] = "missing"

    if gi_skin_cols:
        out["gi_skin_max_tpm"] = gtex_df[gi_skin_cols].max(axis=1, skipna=True)
    else:
        out["gi_skin_max_tpm"] = np.nan

    return out


def _read_single_tsv_from_zip(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        tsv_members = [m for m in zf.namelist() if m.lower().endswith(".tsv")]
        member = tsv_members[0] if tsv_members else zf.namelist()[0]
        with zf.open(member) as fh:
            return pd.read_csv(fh, sep="\t", usecols=usecols, low_memory=False)


def load_hpa_surfaceome_annotations(
    proteinatlas_zip: Path,
    subcellular_zip: Path,
) -> pd.DataFrame:
    """Build strict HPA surfaceome annotation table indexed by uppercase gene_symbol.

    Surfaceome & antigen modality definitions:
      - `hpa_pm_reliability`: highest per-location reliability tier (`Enhanced`/`Supported`/`Approved`/`Uncertain`)
        that specifically annotates `'Plasma membrane'` in `subcellular_location.tsv.zip`.
      - `validated_plasma_membrane`: `'Plasma membrane'` present AND `hpa_pm_reliability` in
        `{'Enhanced', 'Supported', 'Approved'}` (**NEVER `'Uncertain'`**).
      - `predicted_membrane_only`: NOT validated plasma membrane, AND
        `'Predicted membrane proteins'` or `'CD markers'` in `proteinatlas.tsv.zip` `Protein class`.
      - `uncertain_pm_only`: `'Plasma membrane'` present ONLY with `'Uncertain'` reliability and not
        predicted membrane / CD marker.
      - `antigen_modality_class`:
          * `canonical_surface_antigen`: `is_predicted_membrane` AND (`is_validated_plasma_membrane` OR `is_cd_marker`)
          * `predicted_membrane_unconfirmed_loc`: `is_predicted_membrane` without high-conf PM or CD marker
          * `noncanonical_or_intracellular`: `not is_predicted_membrane`
    """
    # Read full subcellular header first so optional per-location reliability columns are detected cleanly.
    sub_all_cols = list(_read_single_tsv_from_zip(subcellular_zip, usecols=None).columns)
    base_sub_cols = ["Gene name", "Reliability", "Main location", "Additional location"]
    present_rel_cols = [c for c in HPA_LOCATION_RELIABILITY_COLS if c in sub_all_cols]
    sub = _read_single_tsv_from_zip(subcellular_zip, usecols=base_sub_cols + present_rel_cols)
    sub["gene_symbol"] = sub["Gene name"].fillna("").astype(str).str.strip().str.upper()
    sub = sub[sub["gene_symbol"] != ""].copy()
    sub["pm_main"] = (
        sub["Main location"].astype("object").fillna("").astype(str).str.contains("Plasma membrane", case=False)
    )
    sub["pm_add"] = (
        sub["Additional location"].astype("object").fillna("").astype(str).str.contains("Plasma membrane", case=False)
    )
    sub["pm_any"] = sub["pm_main"] | sub["pm_add"]
    sub["sub_rel_rank"] = sub["Reliability"].map(HPA_RELIABILITY_ORDER).fillna(0).astype(int)

    # Determine per-row Plasma membrane-specific reliability tier.
    if present_rel_cols:
        pm_rel_vals: list[str] = []
        for _, r in sub.iterrows():
            matched_tier = "missing"
            for tier_col in HPA_LOCATION_RELIABILITY_COLS:
                if tier_col not in present_rel_cols:
                    continue
                val = r[tier_col]
                if pd.notna(val) and "plasma membrane" in str(val).lower():
                    matched_tier = tier_col
                    break
            pm_rel_vals.append(matched_tier)
        sub["pm_rel_row"] = pm_rel_vals
    else:
        sub["pm_rel_row"] = [
            (str(r["Reliability"]).strip() if pd.notna(r["Reliability"]) and str(r["Reliability"]).strip() else "missing")
            if bool(r["pm_any"])
            else "missing"
            for _, r in sub.iterrows()
        ]
    sub["pm_rel_rank"] = sub["pm_rel_row"].map(HPA_RELIABILITY_ORDER).fillna(0).astype(int)

    sub_agg_records: list[dict[str, Any]] = []
    for sym, grp in sub.groupby("gene_symbol", sort=True):
        pm_any = bool(grp["pm_any"].any())
        pm_main = bool(grp["pm_main"].any())
        pm_add = bool(grp["pm_add"].any())

        # Overall subcellular reliability (across any location).
        rel_grp = grp.sort_values("sub_rel_rank", ascending=False)
        raw_rel = rel_grp.iloc[0]["Reliability"]
        overall_rel = str(raw_rel).strip() if pd.notna(raw_rel) and str(raw_rel).strip() else "missing"

        # Plasma membrane-specific reliability (STRICT).
        if pm_any:
            pm_grp = grp[grp["pm_any"]].sort_values("pm_rel_rank", ascending=False)
            pm_rel = str(pm_grp.iloc[0]["pm_rel_row"])
            if pm_rel == "missing":
                # Fallback if per-location columns didn't list PM despite Main/Additional location mentioning it.
                raw_pm_rel = pm_grp.iloc[0]["Reliability"]
                pm_rel = str(raw_pm_rel).strip() if pd.notna(raw_pm_rel) and str(raw_pm_rel).strip() else "missing"
        else:
            pm_rel = "missing"

        # Strictly exclude 'Uncertain' (and missing) from validated_plasma_membrane!
        is_validated_pm = bool(pm_any and pm_rel in HPA_HIGH_CONFIDENCE_TIERS)
        sub_agg_records.append(
            {
                "gene_symbol": sym,
                "is_main_plasma_membrane": pm_main,
                "is_additional_plasma_membrane": pm_add,
                "is_plasma_membrane_any": pm_any,
                "hpa_pm_reliability": pm_rel,
                "is_validated_plasma_membrane": is_validated_pm,
                "subcellular_reliability": overall_rel,
            }
        )
    sub_df = pd.DataFrame(sub_agg_records).set_index("gene_symbol")

    pa_cols = [
        "Gene",
        "Ensembl",
        "Protein class",
        "Secretome location",
        "Reliability (IH)",
        "Gene description",
    ]
    pa = _read_single_tsv_from_zip(proteinatlas_zip, usecols=pa_cols)
    pa["gene_symbol"] = pa["Gene"].fillna("").astype(str).str.strip().str.upper()
    pa = pa[pa["gene_symbol"] != ""].copy()
    pa["protein_class"] = pa["Protein class"].astype("object").fillna("").astype(str)
    pa["is_predicted_membrane"] = pa["protein_class"].str.contains("Predicted membrane proteins", case=False)
    pa["is_cd_marker"] = pa["protein_class"].str.contains("CD markers", case=False)
    pa["ih_rel_rank"] = pa["Reliability (IH)"].map(HPA_RELIABILITY_ORDER).fillna(0).astype(int)
    pa = pa.sort_values(
        ["gene_symbol", "is_predicted_membrane", "is_cd_marker", "ih_rel_rank"],
        ascending=[True, False, False, False],
    ).drop_duplicates(subset=["gene_symbol"], keep="first")
    pa = pa.set_index("gene_symbol")

    all_genes = sorted(set(sub_df.index) | set(pa.index))
    merged = pd.DataFrame(index=all_genes)
    merged.index.name = "gene_symbol"
    merged["ensembl_id"] = pa["Ensembl"].reindex(all_genes).astype("object").fillna("").astype(str)
    merged["protein_class"] = pa["protein_class"].reindex(all_genes).astype("object").fillna("").astype(str)
    merged["secretome_location"] = pa["Secretome location"].reindex(all_genes).astype("object").fillna("").astype(str)
    merged["hpa_gene_description"] = pa["Gene description"].reindex(all_genes).astype("object").fillna("").astype(str)
    merged["is_main_plasma_membrane"] = (
        sub_df["is_main_plasma_membrane"].reindex(all_genes).fillna(False).astype(bool)
    )
    merged["is_additional_plasma_membrane"] = (
        sub_df["is_additional_plasma_membrane"].reindex(all_genes).fillna(False).astype(bool)
    )
    merged["is_plasma_membrane_any"] = (
        sub_df["is_plasma_membrane_any"].reindex(all_genes).fillna(False).astype(bool)
    )
    merged["hpa_pm_reliability"] = (
        sub_df["hpa_pm_reliability"].reindex(all_genes).astype("object").fillna("missing").astype(str)
    )
    merged["is_validated_plasma_membrane"] = (
        sub_df["is_validated_plasma_membrane"].reindex(all_genes).fillna(False).astype(bool)
    )
    merged["subcellular_reliability"] = (
        sub_df["subcellular_reliability"].reindex(all_genes).astype("object").fillna("missing").astype(str)
    )
    merged["is_predicted_membrane"] = pa["is_predicted_membrane"].reindex(all_genes).fillna(False).astype(bool)
    merged["is_cd_marker"] = pa["is_cd_marker"].reindex(all_genes).fillna(False).astype(bool)

    tiers: list[str] = []
    modalities: list[str] = []
    for _, row in merged.iterrows():
        val_pm = bool(row["is_validated_plasma_membrane"])
        pred_mem = bool(row["is_predicted_membrane"])
        is_cd = bool(row["is_cd_marker"])
        pm_any = bool(row["is_plasma_membrane_any"])

        if val_pm:
            tiers.append("validated_plasma_membrane")
        elif pred_mem or is_cd:
            tiers.append("predicted_membrane_only")
        elif pm_any:
            tiers.append("uncertain_pm_only")
        else:
            tiers.append("non_surface")

        if pred_mem and (val_pm or is_cd):
            modalities.append("canonical_surface_antigen")
        elif pred_mem:
            modalities.append("predicted_membrane_unconfirmed_loc")
        else:
            modalities.append("noncanonical_or_intracellular")

    merged["surface_evidence_tier"] = tiers
    merged["antigen_modality_class"] = modalities
    merged["extracellular_access_verified"] = False
    merged["in_strict_hpa_surfaceome"] = merged["surface_evidence_tier"].isin(
        {"validated_plasma_membrane", "predicted_membrane_only"}
    )
    return merged


def summarize_hpa_normal_ihc(normal_ihc_zip: Path, target_genes: set[str] | None = None) -> pd.DataFrame:
    """Summarize HPA normal-tissue IHC staining across vital organs while preserving reliability tiers.

    Missing or 'Not representative'/NaN staining is NEVER treated as safe/`Not detected`.
    """
    ihc = _read_single_tsv_from_zip(
        normal_ihc_zip,
        usecols=["Gene name", "Tissue", "Cell type", "Level", "Reliability"],
    )
    ihc["gene_symbol"] = ihc["Gene name"].fillna("").astype(str).str.strip().str.upper()
    if target_genes is not None:
        upper_targets = {str(g).strip().upper() for g in target_genes if str(g).strip()}
        ihc = ihc[ihc["gene_symbol"].isin(upper_targets)].copy()

    ihc["vital_organ"] = ihc["Tissue"].map(HPA_VITAL_ORGAN_MAP)
    ihc = ihc[ihc["vital_organ"].notna()].copy()
    ihc["level_clean"] = ihc["Level"].fillna("").astype(str).str.strip()
    ihc["rel_clean"] = ihc["Reliability"].fillna("").astype(str).str.strip()
    ihc["level_rank"] = ihc["level_clean"].map(HPA_IHC_LEVEL_RANK)
    ihc["rel_rank"] = ihc["rel_clean"].map(HPA_RELIABILITY_ORDER).fillna(0).astype(int)

    # Exclude unmeasured / 'Not representative' rows from measured IHC levels.
    measured = ihc[ihc["level_rank"].notna()].copy()
    measured["level_rank"] = measured["level_rank"].astype(int)
    measured["is_reliable"] = measured["rel_clean"].isin(HPA_HIGH_CONFIDENCE_TIERS)
    measured["is_strict_reliable"] = measured["rel_clean"].isin(HPA_STRICT_HIGH_CONFIDENCE_TIERS)

    records: list[dict[str, Any]] = []
    for sym, grp in measured.groupby("gene_symbol", sort=True):
        # Sort by highest staining level, then highest reliability tier.
        grp_sorted = grp.sort_values(["level_rank", "rel_rank"], ascending=[False, False])
        top = grp_sorted.iloc[0]
        max_level = str(top["level_clean"])
        max_rel = str(top["rel_clean"]) if top["rel_clean"] else "unmeasured"
        max_organ = str(top["vital_organ"])
        max_tissue = str(top["Tissue"])

        # Highest reliability tier present across vital measurements.
        best_rel_row = grp.sort_values("rel_rank", ascending=False).iloc[0]
        best_rel_any = str(best_rel_row["rel_clean"]) if best_rel_row["rel_clean"] else "unmeasured"

        # Restrict to Enhanced/Supported/Approved for high-confidence max level.
        rel_grp = grp[grp["is_reliable"]]
        if not rel_grp.empty:
            rtop = rel_grp.sort_values(["level_rank", "rel_rank"], ascending=[False, False]).iloc[0]
            reliable_max_level = str(rtop["level_clean"])
            reliable_max_rel = str(rtop["rel_clean"])
            reliable_max_organ = str(rtop["vital_organ"])
        else:
            reliable_max_level = "missing"
            reliable_max_rel = "unmeasured"
            reliable_max_organ = "missing"

        # Restrict strictly to Enhanced/Supported (excluding Approved!).
        srel_grp = grp[grp["is_strict_reliable"]]
        if not srel_grp.empty:
            stop = srel_grp.sort_values(["level_rank", "rel_rank"], ascending=[False, False]).iloc[0]
            strict_max_level = str(stop["level_clean"])
            strict_max_rel = str(stop["rel_clean"])
            strict_organ_max = srel_grp.groupby("vital_organ")["level_rank"].max()
            n_organs_strict_measured = int(len(strict_organ_max))
            n_organs_strict_high = int((strict_organ_max >= 3).sum())
            strict_core_ok = REQUIRED_CORE_IHC_ORGANS.issubset(set(strict_organ_max.index))
        else:
            strict_max_level = "missing"
            strict_max_rel = "unmeasured"
            n_organs_strict_measured = 0
            n_organs_strict_high = 0
            strict_core_ok = False

        # Organ-level counts (max level per vital organ).
        organ_max = grp.groupby("vital_organ")["level_rank"].max()
        measured_organs = set(organ_max.index.tolist())
        core_organs_measured = sorted(measured_organs & REQUIRED_CORE_IHC_ORGANS)
        all_core_measured = REQUIRED_CORE_IHC_ORGANS.issubset(measured_organs)
        n_organs_measured = int(len(organ_max))
        partial_coverage = bool((n_organs_measured < MIN_IHC_ORGANS_FOR_FAVORABLE) or (not all_core_measured))
        n_organs_high = int((organ_max >= 3).sum())
        n_organs_high_med = int((organ_max >= 2).sum())
        high_med_organs = sorted(organ_max[organ_max >= 2].index.tolist())

        # Reliability counts at the gene level across vital rows.
        rel_counts = grp["rel_clean"].value_counts().to_dict()
        # Note whether any measured level is gradient-based.
        has_gradient = bool(grp["level_clean"].isin({"Ascending", "Descending"}).any())

        records.append(
            {
                "gene_symbol": sym,
                "hpa_vital_ihc_status": "measured",
                "hpa_vital_max_level": max_level,
                "hpa_vital_max_reliability": max_rel,
                "hpa_vital_best_reliability_tier": best_rel_any,
                "hpa_vital_max_organ": max_organ,
                "hpa_vital_max_tissue": max_tissue,
                "hpa_vital_reliable_max_level": reliable_max_level,
                "hpa_vital_reliable_max_reliability": reliable_max_rel,
                "hpa_vital_reliable_max_organ": reliable_max_organ,
                "hpa_vital_strict_max_level": strict_max_level,
                "hpa_vital_strict_max_reliability": strict_max_rel,
                "hpa_vital_n_organs_strict_measured": n_organs_strict_measured,
                "hpa_vital_n_organs_strict_high": n_organs_strict_high,
                "hpa_vital_strict_all_core_measured": bool(strict_core_ok),
                "hpa_vital_n_organs_measured": n_organs_measured,
                "hpa_vital_core_organs_measured": ";".join(core_organs_measured),
                "hpa_vital_all_core_organs_measured": bool(all_core_measured),
                "partial_ihc_coverage": partial_coverage,
                "hpa_vital_n_organs_high": n_organs_high,
                "hpa_vital_n_organs_high_or_med": n_organs_high_med,
                "hpa_vital_high_med_organs": ";".join(high_med_organs),
                "hpa_vital_n_rows_enhanced": int(rel_counts.get("Enhanced", 0)),
                "hpa_vital_n_rows_supported": int(rel_counts.get("Supported", 0)),
                "hpa_vital_n_rows_approved": int(rel_counts.get("Approved", 0)),
                "hpa_vital_n_rows_uncertain": int(rel_counts.get("Uncertain", 0)),
                "hpa_vital_has_gradient_label": has_gradient,
            }
        )

    if not records:
        return pd.DataFrame(columns=list(missing_ihc_defaults().keys())).rename_axis("gene_symbol")

    return pd.DataFrame(records).set_index("gene_symbol").sort_index()


def missing_ihc_defaults() -> dict[str, Any]:
    """Explicit unmeasured IHC defaults — missing IHC is NEVER treated as safe."""
    return {
        "hpa_vital_ihc_status": "missing",
        "hpa_vital_max_level": "missing",
        "hpa_vital_max_reliability": "unmeasured",
        "hpa_vital_best_reliability_tier": "unmeasured",
        "hpa_vital_max_organ": "missing",
        "hpa_vital_max_tissue": "missing",
        "hpa_vital_reliable_max_level": "missing",
        "hpa_vital_reliable_max_reliability": "unmeasured",
        "hpa_vital_reliable_max_organ": "missing",
        "hpa_vital_strict_max_level": "missing",
        "hpa_vital_strict_max_reliability": "unmeasured",
        "hpa_vital_n_organs_strict_measured": 0,
        "hpa_vital_n_organs_strict_high": 0,
        "hpa_vital_strict_all_core_measured": False,
        "hpa_vital_n_organs_measured": 0,
        "hpa_vital_core_organs_measured": "",
        "hpa_vital_all_core_organs_measured": False,
        "partial_ihc_coverage": True,
        "hpa_vital_n_organs_high": 0,
        "hpa_vital_n_organs_high_or_med": 0,
        "hpa_vital_high_med_organs": "",
        "hpa_vital_n_rows_enhanced": 0,
        "hpa_vital_n_rows_supported": 0,
        "hpa_vital_n_rows_approved": 0,
        "hpa_vital_n_rows_uncertain": 0,
        "hpa_vital_has_gradient_label": False,
    }


def _score_ihc_flag(
    status: str,
    all_lvl: str,
    rel_lvl: str,
    n_organs_high: int,
    partial_coverage: bool,
) -> tuple[str, str]:
    if status != "measured" or all_lvl in {"missing", "unmeasured", ""}:
        return "unmeasured", "ihc_missing_never_safe"
    if rel_lvl == "High" or (all_lvl == "High" and int(n_organs_high) >= 2):
        return "High", ("reliable_ihc_high" if rel_lvl == "High" else "multi_organ_ihc_high")
    if rel_lvl in {"Medium", "Ascending", "Descending"} or all_lvl in {
        "High",
        "Medium",
        "Ascending",
        "Descending",
    }:
        if rel_lvl in {"Medium", "Ascending", "Descending"}:
            return "Moderate", f"reliable_ihc_{rel_lvl.lower()}"
        return "Moderate", f"uncertain_only_ihc_{all_lvl.lower()}"
    if rel_lvl in {"Low", "Not detected"} and all_lvl in {"Low", "Not detected"}:
        if partial_coverage:
            return "Moderate", "ihc_partial_coverage_cap"
        return "Low", f"reliable_ihc_{rel_lvl.lower().replace(' ', '_')}"
    return "Moderate", "uncertain_only_ihc_unconfirmed"


def classify_therapeutic_window_tier(
    vital_max_tpm: float,
    vital_median_tpm: float,
    hpa_vital_ihc_status: str,
    hpa_vital_max_level: str,
    hpa_vital_reliable_max_level: str,
    hpa_vital_n_organs_high: int,
    *,
    hpa_vital_n_organs_measured: int | None = None,
    hpa_vital_all_core_organs_measured: bool | None = None,
    hpa_vital_strict_max_level: str = "missing",
    hpa_vital_n_organs_strict_measured: int | None = None,
    hpa_vital_strict_all_core_organs_measured: bool | None = None,
    hpa_vital_n_organs_strict_high: int = 0,
) -> dict[str, Any]:
    """Transparent, decomposable therapeutic window classifier.

    Guarantees:
      1. Missing/unmeasured IHC NEVER produces `Favorable`.
      2. Partial IHC coverage (<6 vital organs or missing any of Heart/Brain/Kidney/Liver/Lung)
         caps `Favorable` at `Moderate_Caution`.
      3. Emits `therapeutic_window_tier_strict_ihc` excluding `Approved` from high-confidence IHC
         (using only `Enhanced`/`Supported`).
    """
    if not np.isfinite(vital_max_tpm):
        rna_flag = "missing"
        rna_reason = "missing_gtex_rna"
    elif vital_max_tpm >= RNA_HIGH_MAX_TPM or (
        np.isfinite(vital_median_tpm) and vital_median_tpm >= RNA_HIGH_MEDIAN_TPM
    ):
        rna_flag = "High"
        rna_reason = f"vital_max>={RNA_HIGH_MAX_TPM:.0f}_or_median>={RNA_HIGH_MEDIAN_TPM:.0f}"
    elif vital_max_tpm >= RNA_MOD_MAX_TPM or (
        np.isfinite(vital_median_tpm) and vital_median_tpm >= RNA_MOD_MEDIAN_TPM
    ):
        rna_flag = "Moderate"
        rna_reason = f"vital_max>={RNA_MOD_MAX_TPM:.0f}_or_median>={RNA_MOD_MEDIAN_TPM:.0f}"
    else:
        rna_flag = "Low"
        rna_reason = f"vital_max<{RNA_MOD_MAX_TPM:.0f}_and_median<{RNA_MOD_MEDIAN_TPM:.0f}"

    status = str(hpa_vital_ihc_status or "missing").strip().lower()
    rel_lvl = str(hpa_vital_reliable_max_level or "missing").strip()
    all_lvl = str(hpa_vital_max_level or "missing").strip()
    strict_lvl = str(hpa_vital_strict_max_level or "missing").strip()

    # Partial coverage check (explicitly enforced when coverage args are provided).
    if hpa_vital_n_organs_measured is not None or hpa_vital_all_core_organs_measured is not None:
        n_meas = int(hpa_vital_n_organs_measured) if hpa_vital_n_organs_measured is not None else 0
        core_ok = bool(hpa_vital_all_core_organs_measured) if hpa_vital_all_core_organs_measured is not None else False
        partial_cov = bool((n_meas < MIN_IHC_ORGANS_FOR_FAVORABLE) or (not core_ok))
    else:
        partial_cov = False

    ihc_flag, ihc_reason = _score_ihc_flag(status, all_lvl, rel_lvl, int(hpa_vital_n_organs_high), partial_cov)

    if rna_flag == "High" or ihc_flag == "High":
        tier = "High_Vital_Organ_Risk"
    elif rna_flag in {"Moderate", "missing"} or ihc_flag in {"Moderate", "unmeasured"}:
        tier = "Moderate_Caution"
    else:
        tier = "Favorable"

    # Strict tier: only Enhanced/Supported count as high-confidence IHC (Approved excluded).
    if hpa_vital_n_organs_strict_measured is not None or hpa_vital_strict_all_core_organs_measured is not None:
        ns_meas = int(hpa_vital_n_organs_strict_measured) if hpa_vital_n_organs_strict_measured is not None else 0
        score_ok = (
            bool(hpa_vital_strict_all_core_organs_measured)
            if hpa_vital_strict_all_core_organs_measured is not None
            else False
        )
        strict_partial = bool((ns_meas < MIN_IHC_ORGANS_FOR_FAVORABLE) or (not score_ok))
    else:
        strict_partial = partial_cov

    ihc_flag_strict, ihc_reason_strict = _score_ihc_flag(
        status,
        all_lvl,
        strict_lvl,
        int(hpa_vital_n_organs_strict_high or hpa_vital_n_organs_high),
        strict_partial,
    )
    if rna_flag == "High" or ihc_flag_strict == "High":
        tier_strict = "High_Vital_Organ_Risk"
    elif rna_flag in {"Moderate", "missing"} or ihc_flag_strict in {"Moderate", "unmeasured"}:
        tier_strict = "Moderate_Caution"
    else:
        tier_strict = "Favorable"

    return {
        "rna_risk_flag": rna_flag,
        "ihc_risk_flag": ihc_flag,
        "partial_ihc_coverage": partial_cov if (status == "measured") else True,
        "therapeutic_window_tier": tier,
        "window_tier_reason": f"rna={rna_flag}({rna_reason});ihc={ihc_flag}({ihc_reason})",
        "ihc_risk_flag_strict": ihc_flag_strict,
        "therapeutic_window_tier_strict_ihc": tier_strict,
        "window_tier_strict_reason": f"rna={rna_flag}({rna_reason});strict_ihc={ihc_flag_strict}({ihc_reason_strict})",
    }


# ---------------------------------------------------------------------------
# DepMap Sarcoma Expression Loading (with ACH-001275 exclusion & dedup)
# ---------------------------------------------------------------------------


def load_depmap_sarcoma_expression(
    model_csv: Path,
    expr_csv: Path,
    *,
    exclude_model_ids: Sequence[str] = QC_EXCLUDED_OS_MODEL_IDS,
) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, Any]]:
    """Load DepMap log2(TPM+1) expression for the 8 sarcoma subtypes.

    Reuses `_deduplicate_models` from `preprocess.py` for deterministic PatientID deduplication
    and explicitly excludes `ACH-001275` (SS18::SSX2 synovial sarcoma mislabel) from `OS`.
    """
    model_df = pd.read_csv(model_csv, low_memory=False)
    model_df["ModelID"] = model_df["ModelID"].astype(str).str.strip()
    for col in ("OncotreePrimaryDisease", "OncotreeSubtype", "OncotreeLineage"):
        model_df[col] = model_df[col].fillna("").astype(str).str.strip()

    # Read only ModelID index first to identify subtype lines without reading full 500MB twice unnecessarily.
    expr_ids_df = pd.read_csv(expr_csv, usecols=[0], low_memory=False)
    expr_model_ids = expr_ids_df.iloc[:, 0].astype(str).str.strip().tolist()
    expr_id_set = set(expr_model_ids)
    exclude_set = {str(x).strip() for x in exclude_model_ids if str(x).strip()}

    raw_masks: dict[str, pd.Series] = {
        "Ewing": model_df["OncotreePrimaryDisease"] == "Ewing Sarcoma",
        "OS": (model_df["OncotreePrimaryDisease"] == "Osteosarcoma") & (~model_df["ModelID"].isin(exclude_set)),
        "RMS": model_df["OncotreePrimaryDisease"] == "Rhabdomyosarcoma",
        "LMS": model_df["OncotreePrimaryDisease"] == "Leiomyosarcoma",
        "DDLPS": model_df["OncotreeSubtype"] == "Dedifferentiated Liposarcoma",
        "UPS": model_df["OncotreePrimaryDisease"].str.startswith("Undifferentiated Pleomorphic Sarcoma"),
        "SS": model_df["OncotreePrimaryDisease"] == "Synovial Sarcoma",
        "MPNST": model_df["OncotreeSubtype"] == "Malignant Peripheral Nerve Sheath Tumor",
    }

    # Pre-check which rows belong to sarcoma subtypes so we read only those ~106 rows from the 500MB CSV.
    candidate_ids: set[str] = set()
    for mask in raw_masks.values():
        candidate_ids.update(model_df.loc[mask, "ModelID"].tolist())
    candidate_ids &= expr_id_set

    keep_row_indices = {i + 1 for i, mid in enumerate(expr_model_ids) if mid in candidate_ids}
    expr_sub = pd.read_csv(
        expr_csv,
        skiprows=lambda idx: idx > 0 and idx not in keep_row_indices,
        low_memory=False,
    )
    id_col = str(expr_sub.columns[0])
    expr_sub = expr_sub.set_index(id_col)
    expr_sub.index = expr_sub.index.astype(str).str.strip()
    expr_sub.index.name = "ModelID"

    # Parse gene symbol columns (collapse duplicate symbols by max log2(TPM+1)).
    sym_map: dict[str, str] = {}
    for col in expr_sub.columns:
        sym, _ = parse_gene_column(col)
        if sym:
            sym_map[col] = sym
    expr_sub = expr_sub[list(sym_map.keys())].apply(pd.to_numeric, errors="coerce")
    expr_sub.columns = [sym_map[c] for c in expr_sub.columns]
    if expr_sub.columns.duplicated().any():
        expr_sub = expr_sub.T.groupby(level=0, sort=True).max().T

    missing_rate = expr_sub.isna().mean(axis=1)
    subtype_models: dict[str, list[str]] = {}
    subtype_stats: dict[str, dict[str, Any]] = {}
    selected_ids: list[str] = []

    os_raw_in_expr = int(
        ((model_df["OncotreePrimaryDisease"] == "Osteosarcoma") & model_df["ModelID"].isin(expr_id_set)).sum()
    )
    ach_excluded_present = bool(
        ((model_df["ModelID"].isin(exclude_set)) & model_df["ModelID"].isin(expr_id_set)).any()
    )

    for st_name in DEPMAP_SUBTYPE_ORDER:
        sub_meta = model_df[raw_masks[st_name]].copy()
        raw_in_expr = int(sub_meta["ModelID"].isin(expr_id_set).sum())
        dedup_df, n_dup = _deduplicate_models(sub_meta, expr_id_set, missing_rate, deduplicate=True)
        ids = sorted(dedup_df["ModelID"].tolist())
        subtype_models[st_name] = ids
        selected_ids.extend(ids)
        subtype_stats[st_name] = {
            "n_models_dedup": int(len(ids)),
            "n_models_raw_in_expr": raw_in_expr,
            "n_patient_duplicates_removed": int(n_dup),
        }

    unique_ids = sorted(set(selected_ids))
    expr_dedup = expr_sub.loc[expr_sub.index.intersection(unique_ids)].sort_index()
    # Double-check ACH-001275 is not present in OS or overall matrix.
    for ex_id in exclude_set:
        if ex_id in subtype_models.get("OS", []):
            raise RuntimeError(f"QC-excluded model {ex_id} leaked into OS subtype!")

    qc_meta = {
        "exclude_model_ids_from_os": sorted(exclude_set),
        "ach_001275_present_in_depmap_expr": ach_excluded_present,
        "ach_001275_excluded_from_os": "ACH-001275" not in subtype_models.get("OS", []),
        "os_raw_in_expr_before_exclusion": os_raw_in_expr,
        "n_unique_sarcoma_models_dedup": int(len(expr_dedup)),
        "subtypes": subtype_stats,
        "deduplication_method": "preprocess._deduplicate_models (lowest missingness per PatientID)",
    }
    return expr_dedup, subtype_models, qc_meta


# ---------------------------------------------------------------------------
# Part A: Key Sarcoma Dependencies Therapeutic Window
# ---------------------------------------------------------------------------


def select_part_a_genes(results_dir: Path, common_essentials_csv: Path, top_n_per_subtype: int = 5) -> dict[str, list[str]]:
    """Collect curated key sarcoma dependencies plus top non-CE CRISPR hits per subtype."""
    ce_set = load_common_essentials(common_essentials_csv) if common_essentials_csv.exists() else set()
    gene_sources: dict[str, list[str]] = {g: ["curated_key_dependency"] for g in KEY_SARCOMA_DEPENDENCIES}

    target_files = sorted(results_dir.glob("target_genes_*.csv"))
    for path in target_files:
        subtype_slug = path.stem.replace("target_genes_", "")
        try:
            df = pd.read_csv(
                path,
                usecols=["gene_symbol", "sarcoma_mean", "mean_diff", "fdr", "cohens_d"],
            )
        except Exception as exc:
            logger.warning("Skipping %s while selecting top non-CE hits: %s", path.name, exc)
            continue
        df["gene_symbol"] = df["gene_symbol"].astype(str).str.strip().str.upper()
        # Select true sarcoma dependencies (mean_diff < -0.2, sarcoma_mean < -0.5, non-common-essential).
        dep = df[
            (~df["gene_symbol"].isin(ce_set))
            & (pd.to_numeric(df["mean_diff"], errors="coerce") < -0.2)
            & (pd.to_numeric(df["sarcoma_mean"], errors="coerce") < -0.5)
        ].sort_values(["fdr", "mean_diff"], ascending=[True, True])
        for sym in dep["gene_symbol"].head(top_n_per_subtype).tolist():
            tag = f"top_hit:{subtype_slug}"
            gene_sources.setdefault(sym, []).append(tag)

    return gene_sources


def build_part_a_dependencies_table(
    gene_sources: dict[str, list[str]],
    gtex_summary: pd.DataFrame,
    hpa_ihc_summary: pd.DataFrame,
    hpa_surf: pd.DataFrame,
    results_dir: Path,
) -> pd.DataFrame:
    """Assemble Part A normal-organ therapeutic window table for key sarcoma dependencies."""
    # Load pan-sarcoma CRISPR stats if available for reference context.
    pan_stats: dict[str, dict[str, float]] = {}
    pan_path = results_dir / "target_genes_pan_sarcoma.csv"
    if pan_path.exists():
        pan_df = pd.read_csv(
            pan_path,
            usecols=["gene_symbol", "sarcoma_mean", "control_mean", "mean_diff", "fdr"],
        )
        pan_df["gene_symbol"] = pan_df["gene_symbol"].astype(str).str.strip().str.upper()
        for _, row in pan_df.drop_duplicates("gene_symbol").iterrows():
            pan_stats[str(row["gene_symbol"])] = {
                "pan_sarcoma_crispr_mean": float(row["sarcoma_mean"]) if pd.notna(row["sarcoma_mean"]) else np.nan,
                "pan_sarcoma_crispr_diff": float(row["mean_diff"]) if pd.notna(row["mean_diff"]) else np.nan,
                "pan_sarcoma_crispr_fdr": float(row["fdr"]) if pd.notna(row["fdr"]) else np.nan,
            }

    ihc_default = missing_ihc_defaults()
    ordered_genes = list(KEY_SARCOMA_DEPENDENCIES) + sorted(
        set(gene_sources.keys()) - set(KEY_SARCOMA_DEPENDENCIES)
    )
    rows: list[dict[str, Any]] = []
    for sym in ordered_genes:
        sources = gene_sources.get(sym, [])
        is_curated = sym in KEY_SARCOMA_DEPENDENCIES

        rec: dict[str, Any] = {
            "gene_symbol": sym,
            "is_curated_key_dependency": is_curated,
            "source_group": "curated_key_dependency" if is_curated else "top_subtype_crispr_hit",
            "source_tags": ";".join(sources),
        }
        rec.update(
            pan_stats.get(
                sym,
                {
                    "pan_sarcoma_crispr_mean": np.nan,
                    "pan_sarcoma_crispr_diff": np.nan,
                    "pan_sarcoma_crispr_fdr": np.nan,
                },
            )
        )

        # GTEx v10 vital-organ metrics.
        if sym in gtex_summary.index:
            grow = gtex_summary.loc[sym]
            for col in gtex_summary.columns:
                rec[col] = grow[col]
        else:
            for col in gtex_summary.columns:
                rec[col] = "missing" if col.endswith("_organ") else np.nan

        # HPA normal IHC metrics (never treat missing as safe!).
        if sym in hpa_ihc_summary.index:
            irow = hpa_ihc_summary.loc[sym]
            for col in ihc_default:
                rec[col] = irow[col]
        else:
            rec.update(ihc_default)

        # Surface accessibility note.
        if sym in hpa_surf.index:
            rec["surface_evidence_tier"] = str(hpa_surf.loc[sym, "surface_evidence_tier"])
        else:
            rec["surface_evidence_tier"] = "non_surface"

        tier_info = classify_therapeutic_window_tier(
            vital_max_tpm=float(rec["vital_max_tpm"]) if pd.notna(rec["vital_max_tpm"]) else np.nan,
            vital_median_tpm=float(rec["vital_median_tpm"]) if pd.notna(rec["vital_median_tpm"]) else np.nan,
            hpa_vital_ihc_status=str(rec["hpa_vital_ihc_status"]),
            hpa_vital_max_level=str(rec["hpa_vital_max_level"]),
            hpa_vital_reliable_max_level=str(rec["hpa_vital_reliable_max_level"]),
            hpa_vital_n_organs_high=int(rec["hpa_vital_n_organs_high"]),
            hpa_vital_n_organs_measured=int(rec["hpa_vital_n_organs_measured"]),
            hpa_vital_all_core_organs_measured=bool(rec["hpa_vital_all_core_organs_measured"]),
            hpa_vital_strict_max_level=str(rec["hpa_vital_strict_max_level"]),
            hpa_vital_n_organs_strict_measured=int(rec["hpa_vital_n_organs_strict_measured"]),
            hpa_vital_strict_all_core_organs_measured=bool(rec["hpa_vital_strict_all_core_measured"]),
            hpa_vital_n_organs_strict_high=int(rec["hpa_vital_n_organs_strict_high"]),
        )
        rec.update(tier_info)
        rec["biological_caveat"] = _BIOLOGICAL_CAVEAT_FXN if sym == "FXN" else ""
        rows.append(rec)

    df = pd.DataFrame(rows)
    tier_order = {"Favorable": 0, "Moderate_Caution": 1, "High_Vital_Organ_Risk": 2}
    df["_tier_sort"] = df["therapeutic_window_tier"].map(tier_order).fillna(3)
    df = df.sort_values(
        ["is_curated_key_dependency", "_tier_sort", "vital_max_tpm", "gene_symbol"],
        ascending=[False, True, True, True],
        na_position="last",
    ).drop(columns=["_tier_sort"]).reset_index(drop=True)
    return _sanitize_finite_df(df)


# ---------------------------------------------------------------------------
# Part B: Genome-Wide Surfaceome Screening & Panel Selection
# ---------------------------------------------------------------------------


def screen_depmap_surfaceome(
    depmap_expr: pd.DataFrame,
    subtype_models: dict[str, list[str]],
    hpa_surf: pd.DataFrame,
    gtex_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Screen all strict HPA surfaceome genes (+ clinical positive controls) in DepMap vs GTEx v10.

    Uses strictly matched log2(TPM+1) units between DepMap and GTEx v10.
    """
    surf_genes = set(hpa_surf.loc[hpa_surf["in_strict_hpa_surfaceome"]].index)
    pos_set = set(CLINICAL_POSITIVE_CONTROLS)
    screen_genes = sorted((surf_genes | pos_set) & set(depmap_expr.columns))

    expr_mat = depmap_expr[screen_genes]
    gtex_vmax = gtex_summary["vital_max_tpm"].reindex(screen_genes)
    gtex_vmed = gtex_summary["vital_median_tpm"].reindex(screen_genes)
    gtex_vmax_log2 = _log2p1(gtex_vmax.to_numpy(dtype=np.float64))
    gtex_vmed_log2 = _log2p1(gtex_vmed.to_numpy(dtype=np.float64))

    sub_medians: dict[str, np.ndarray] = {}
    sub_fracs: dict[str, np.ndarray] = {}
    for st_name in DEPMAP_SUBTYPE_ORDER:
        ids = [mid for mid in subtype_models.get(st_name, []) if mid in expr_mat.index]
        if ids:
            sub_df = expr_mat.loc[ids]
            sub_medians[st_name] = sub_df.median(axis=0, skipna=True).to_numpy(dtype=np.float64)
            sub_fracs[st_name] = (sub_df >= np.log2(10.0 + 1.0)).mean(axis=0, skipna=True).to_numpy(dtype=np.float64)
        else:
            sub_medians[st_name] = np.full(len(screen_genes), np.nan)
            sub_fracs[st_name] = np.full(len(screen_genes), np.nan)

    med_stack = np.vstack([sub_medians[st] for st in DEPMAP_SUBTYPE_ORDER])  # (8, G)
    all_nan_col = np.all(~np.isfinite(med_stack), axis=0)
    safe_stack = np.where(np.isfinite(med_stack), med_stack, -np.inf)
    best_idx = np.argmax(safe_stack, axis=0)
    best_med = np.where(all_nan_col, np.nan, safe_stack[best_idx, np.arange(len(screen_genes))])
    best_sub = np.where(all_nan_col, "missing", np.array(DEPMAP_SUBTYPE_ORDER, dtype=object)[best_idx])
    best_frac = np.array([sub_fracs[DEPMAP_SUBTYPE_ORDER[best_idx[i]]][i] for i in range(len(screen_genes))])
    best_frac = np.where(all_nan_col, np.nan, best_frac)

    pan_med = expr_mat.median(axis=0, skipna=True).to_numpy(dtype=np.float64)
    log2_diff_vmax = best_med - gtex_vmax_log2
    log2_diff_vmed = best_med - gtex_vmed_log2

    rows: dict[str, Any] = {
        "gene_symbol": screen_genes,
        "is_clinical_positive_control": [g in pos_set for g in screen_genes],
        "depmap_pan_sarcoma_median_log2tpm": pan_med,
        "depmap_best_subtype": best_sub,
        "depmap_best_subtype_median_log2tpm": best_med,
        "depmap_best_subtype_frac_tpm_ge_10": best_frac,
        "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max": log2_diff_vmax,
        "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_median": log2_diff_vmed,
        "vital_max_tpm": gtex_vmax.to_numpy(dtype=np.float64),
        "vital_median_tpm": gtex_vmed.to_numpy(dtype=np.float64),
        "vital_max_organ": gtex_summary["vital_max_organ"].reindex(screen_genes).fillna("missing").tolist(),
        "nonvital_max_tpm": gtex_summary["nonvital_max_tpm"].reindex(screen_genes).to_numpy(dtype=np.float64),
        "nonvital_max_organ": gtex_summary["nonvital_max_organ"].reindex(screen_genes).fillna("missing").tolist(),
        "gi_skin_max_tpm": gtex_summary["gi_skin_max_tpm"].reindex(screen_genes).to_numpy(dtype=np.float64),
    }
    for st_name in DEPMAP_SUBTYPE_ORDER:
        rows[f"depmap_median_log2tpm_{st_name.lower()}"] = sub_medians[st_name]

    df = pd.DataFrame(rows).set_index("gene_symbol")

    # Join surfaceome annotation tier & antigen modality columns.
    surf_cols = [
        "surface_evidence_tier",
        "antigen_modality_class",
        "extracellular_access_verified",
        "in_strict_hpa_surfaceome",
        "is_validated_plasma_membrane",
        "is_main_plasma_membrane",
        "is_additional_plasma_membrane",
        "is_plasma_membrane_any",
        "hpa_pm_reliability",
        "subcellular_reliability",
        "is_predicted_membrane",
        "is_cd_marker",
        "secretome_location",
        "protein_class",
    ]
    df = df.join(hpa_surf[surf_cols], how="left")
    df["surface_evidence_tier"] = df["surface_evidence_tier"].astype("object").fillna("non_surface").astype(str)
    df["antigen_modality_class"] = (
        df["antigen_modality_class"].astype("object").fillna("noncanonical_or_intracellular").astype(str)
    )
    df["extracellular_access_verified"] = False
    df["hpa_pm_reliability"] = df["hpa_pm_reliability"].astype("object").fillna("missing").astype(str)
    mask_ctrl_non = (~df["in_strict_hpa_surfaceome"].fillna(False)) & df["is_clinical_positive_control"]
    df.loc[mask_ctrl_non, "surface_evidence_tier"] = "clinical_control_not_hpa_membrane"

    # Transparent screening score favoring:
    #   high pure-tumor subtype expression + strong matched log2(TPM+1) diff over vital max + validated PM bonus.
    expr_clip = np.clip(df["depmap_best_subtype_median_log2tpm"].fillna(0.0), 0.0, 10.0)
    fc_clip = np.clip(df["depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max"].fillna(-5.0), -5.0, 8.0)
    pm_bonus = np.where(df["surface_evidence_tier"] == "validated_plasma_membrane", 0.75, 0.0)
    cd_bonus = np.where(df["is_cd_marker"].fillna(False), 0.25, 0.0)
    low_vital_bonus = np.where(df["vital_max_tpm"].fillna(np.inf) < 5.0, 1.0, 0.0)
    df["depmap_surface_screen_score"] = (
        0.5 * expr_clip + 1.0 * fc_clip + pm_bonus + cd_bonus + low_vital_bonus
    )

    return _sanitize_finite_df(df.sort_values("depmap_surface_screen_score", ascending=False))


def select_surfaceome_cbioportal_panel(
    screen_df: pd.DataFrame,
    part_a_genes: Sequence[str],
    *,
    max_total_genes: int = 235,
) -> list[str]:
    """Select deterministic ~180-250 gene panel for cBioPortal patient validation.

    Includes:
      1. All 23 clinical positive controls
      2. All TME signature genes (`stromal_caf_ecm`, `immune_composite`)
      3. Key sarcoma dependency genes (Part A curated + top hits)
      4. Top DepMap-screened sarcoma surfaceome candidates (pan-sarcoma + top per subtype)
    """
    panel: set[str] = set()
    for g in CLINICAL_POSITIVE_CONTROLS:
        panel.add(g.upper())
    for sig_genes in SURFACEOME_TME_SIGNATURES.values():
        for g in sig_genes:
            panel.add(g.upper())
    for g in KEY_SARCOMA_DEPENDENCIES:
        panel.add(g.upper())
    for g in part_a_genes:
        panel.add(str(g).strip().upper())

    # Prefer well-expressed tumor-surface candidates with positive window over vital organs.
    cand = screen_df[
        screen_df["in_strict_hpa_surfaceome"].fillna(False)
        & (screen_df["depmap_best_subtype_median_log2tpm"] >= np.log2(10.0 + 1.0))
        & (screen_df["vital_max_tpm"] < 10.0)
        & (screen_df["depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max"] >= 1.0)
    ].copy()

    # Reserve balanced coverage across all 8 sarcoma subtypes (top 10 validated/top per subtype).
    for st_name in DEPMAP_SUBTYPE_ORDER:
        sub_c = cand[cand["depmap_best_subtype"] == st_name].sort_values(
            "depmap_surface_screen_score", ascending=False
        )
        for g in sub_c.head(12).index.tolist():
            if len(panel) >= max_total_genes:
                break
            panel.add(g)

    # Fill remainder with top overall validated_plasma_membrane then overall strict surfaceome candidates.
    for tier_filter in (["validated_plasma_membrane"], ["validated_plasma_membrane", "predicted_membrane_only"]):
        pool = cand[cand["surface_evidence_tier"].isin(tier_filter)].sort_values(
            "depmap_surface_screen_score", ascending=False
        )
        for g in pool.index.tolist():
            if len(panel) >= max_total_genes:
                break
            panel.add(g)

    return sorted(panel)


# ---------------------------------------------------------------------------
# cBioPortal Patient Cohort Loaders (TCGA-SARC n=251, TARGET-OS n=88)
# ---------------------------------------------------------------------------


def load_tcga_sarc_surfaceome_bundle(tarball_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load TCGA-SARC primary patient samples (n=251 expected) and log2(RSEM+1) expression."""
    with tarfile.open(tarball_path, mode="r:*") as tf:
        pat_m = _find_member_in_tar(tf, "data_clinical_patient.txt")
        smp_m = _find_member_in_tar(tf, "data_clinical_sample.txt")
        expr_m = _find_member_in_tar(tf, "data_mrna_seq_v2_rsem.txt")
        meta_m = _find_member_in_tar(tf, "meta_fetch.json")
        if pat_m is None or smp_m is None or expr_m is None:
            raise ValueError(f"TCGA-SARC tarball {tarball_path.name} missing required cBioPortal files.")
        pat_df = _read_cbioportal_tsv(tf.extractfile(pat_m))
        smp_df = _read_cbioportal_tsv(tf.extractfile(smp_m))
        expr_raw = _read_cbioportal_tsv(tf.extractfile(expr_m))
        meta_fetch = json.loads(tf.extractfile(meta_m).read().decode("utf-8")) if meta_m else {}

    clin = smp_df.merge(pat_df, on="PATIENT_ID", how="left", suffixes=("", "_PAT"))
    clin["SAMPLE_ID"] = clin["SAMPLE_ID"].astype(str).str.strip()
    clin["PATIENT_ID"] = clin["PATIENT_ID"].astype(str).str.strip()

    # Keep primary tumor samples only (matching analyze_patient_cohort.py -> n=251).
    sample_type_col = "SAMPLE_TYPE" if "SAMPLE_TYPE" in clin.columns else None
    is_norm = [
        _is_normal_sample(sid, clin.loc[i, sample_type_col] if sample_type_col else None)
        for i, sid in enumerate(clin["SAMPLE_ID"])
    ]
    is_prim = [
        _is_primary_sample(sid, clin.loc[i, sample_type_col] if sample_type_col else None)
        for i, sid in enumerate(clin["SAMPLE_ID"])
    ]
    clin = clin[(~pd.Series(is_norm, index=clin.index)) & pd.Series(is_prim, index=clin.index)].copy()
    clin["subtype"] = [
        _harmonize_subtype(
            row.get("CANCER_TYPE_DETAILED"),
            row.get("ONCOTREE_CODE"),
            row.get("SUBTYPE"),
        )[0]
        for _, row in clin.iterrows()
    ]

    # Exclude benign/non-sarcoma Desmoid/Aggressive Fibromatosis (matches analyze_patient_cohort.py -> n=251).
    n_excluded_desmoid = int((clin["subtype"] == "Desmoid").sum())
    clin = clin[clin["subtype"] != "Desmoid"].copy()

    expr_raw["Hugo_Symbol"] = expr_raw["Hugo_Symbol"].fillna("").astype(str).str.strip().str.upper()
    expr_raw = expr_raw[expr_raw["Hugo_Symbol"] != ""].copy()
    sample_cols = [c for c in expr_raw.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id"}]
    for c in sample_cols:
        expr_raw[c] = pd.to_numeric(expr_raw[c], errors="coerce")
    expr_g = expr_raw.groupby("Hugo_Symbol", sort=True)[sample_cols].median()
    expr_g = expr_g.T  # rows=SAMPLE_ID, cols=gene_symbol
    expr_g.index = expr_g.index.astype(str).str.strip()

    # Intersect primary clinical samples with expression matrix and deduplicate by PATIENT_ID.
    clin = clin[clin["SAMPLE_ID"].isin(expr_g.index)].sort_values(["PATIENT_ID", "SAMPLE_ID"])
    clin = clin.drop_duplicates(subset=["PATIENT_ID"], keep="first").set_index("SAMPLE_ID")
    expr_log2 = _log2p1(expr_g.loc[clin.index].to_numpy(dtype=np.float64))
    expr_log2_df = pd.DataFrame(expr_log2, index=clin.index, columns=expr_g.columns)

    meta = {
        "study_id": meta_fetch.get("study_id", "sarc_tcga_pan_can_atlas_2018"),
        "molecular_profile_id": meta_fetch.get("molecular_profile_id", "sarc_tcga_pan_can_atlas_2018_rna_seq_v2_mrna"),
        "expression_unit": "log2(RSEM+1)",
        "n_patients": int(len(clin)),
        "n_excluded_non_sarcoma_desmoid": n_excluded_desmoid,
        "n_genes": int(expr_log2_df.shape[1]),
        "subtype_counts": {str(k): int(v) for k, v in clin["subtype"].value_counts().items()},
    }
    return expr_log2_df, clin, meta


def load_target_os_surfaceome_bundle(tarball_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load TARGET-OS primary patient samples (n=88 expected) and log2(TPM+1) expression."""
    with tarfile.open(tarball_path, mode="r:*") as tf:
        pat_m = _find_member_in_tar(tf, "data_clinical_patient.txt")
        smp_m = _find_member_in_tar(tf, "data_clinical_sample.txt")
        expr_m = _find_member_in_tar(tf, "data_mrna_seq_v2_rsem.txt")
        meta_m = _find_member_in_tar(tf, "meta_fetch.json")
        if pat_m is None or smp_m is None or expr_m is None:
            raise ValueError(f"TARGET-OS tarball {tarball_path.name} missing required cBioPortal files.")
        pat_df = _read_cbioportal_tsv(tf.extractfile(pat_m))
        smp_df = _read_cbioportal_tsv(tf.extractfile(smp_m))
        expr_raw = _read_cbioportal_tsv(tf.extractfile(expr_m))
        meta_fetch = json.loads(tf.extractfile(meta_m).read().decode("utf-8")) if meta_m else {}

    clin = smp_df.merge(pat_df, on="PATIENT_ID", how="left", suffixes=("", "_PAT"))
    clin["SAMPLE_ID"] = clin["SAMPLE_ID"].astype(str).str.strip()
    clin["PATIENT_ID"] = clin["PATIENT_ID"].astype(str).str.strip()

    is_norm = [
        _is_normal_pediatric_sample(
            row["SAMPLE_ID"],
            row["PATIENT_ID"],
            row.get("SPECIMEN_TYPE"),
            row.get("SAMPLE_TYPE"),
        )
        for _, row in clin.iterrows()
    ]
    is_prim = [
        _is_primary_pediatric_sample(
            row["SAMPLE_ID"],
            row.get("SPECIMEN_TYPE"),
            row.get("SAMPLE_TYPE"),
        )
        for _, row in clin.iterrows()
    ]
    clin = clin[(~pd.Series(is_norm, index=clin.index)) & pd.Series(is_prim, index=clin.index)].copy()

    expr_raw["Hugo_Symbol"] = expr_raw["Hugo_Symbol"].fillna("").astype(str).str.strip().str.upper()
    expr_raw = expr_raw[expr_raw["Hugo_Symbol"] != ""].copy()
    sample_cols = [c for c in expr_raw.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id"}]
    for c in sample_cols:
        expr_raw[c] = pd.to_numeric(expr_raw[c], errors="coerce")
    expr_g = expr_raw.groupby("Hugo_Symbol", sort=True)[sample_cols].median().T
    expr_g.index = expr_g.index.astype(str).str.strip()

    clin = clin[clin["SAMPLE_ID"].isin(expr_g.index)].sort_values(["PATIENT_ID", "SAMPLE_ID"])
    clin = clin.drop_duplicates(subset=["PATIENT_ID"], keep="first").set_index("SAMPLE_ID")
    expr_log2 = _log2p1(expr_g.loc[clin.index].to_numpy(dtype=np.float64))
    expr_log2_df = pd.DataFrame(expr_log2, index=clin.index, columns=expr_g.columns)

    meta = {
        "study_id": meta_fetch.get("study_id", "os_target_gdc"),
        "molecular_profile_id": meta_fetch.get("molecular_profile_id", "os_target_gdc_mrna_seq_tpm"),
        "expression_unit": "log2(TPM+1)",
        "n_patients": int(len(clin)),
        "n_genes": int(expr_log2_df.shape[1]),
    }
    return expr_log2_df, clin, meta


def _compute_mean_z_signature(expr_log2: pd.DataFrame, genes: Sequence[str], *, exclude_gene: str | None = None) -> pd.Series:
    """Compute mean z-score signature across genes, optionally excluding the queried gene (leave-one-out)."""
    ex = exclude_gene.upper() if exclude_gene else None
    present = [g.upper() for g in genes if g.upper() in expr_log2.columns and g.upper() != ex]
    if not present:
        return pd.Series(np.nan, index=expr_log2.index)
    sub = expr_log2[present]
    mu = sub.mean(axis=0, skipna=True)
    sd = sub.std(axis=0, ddof=1, skipna=True).replace(0.0, np.nan)
    z = (sub - mu) / sd
    return z.mean(axis=1, skipna=True)


def classify_compartment(
    depmap_matched_median_log2tpm: float,
    rho_caf: float,
    rho_immune: float,
    *,
    patient_measured: bool = True,
) -> str:
    """Classify a surface target as putative_tumor_intrinsic, caf_stroma_enriched,
    immune_microenv_enriched, mixed, indeterminate, or not_in_patient_panel.

    Strict missing-correlation policy:
      - If not measured in any patient cohort -> `not_in_patient_panel`.
      - If either `rho_caf` or `rho_immune` is non-finite/missing -> `indeterminate`
        (ZERO `-9.0` sentinel fill bias!).
    """
    if not patient_measured:
        return "not_in_patient_panel"
    if not (np.isfinite(rho_caf) and np.isfinite(rho_immune)):
        return "indeterminate"

    r_caf = float(rho_caf)
    r_imm = float(rho_immune)
    pure_high = (
        np.isfinite(depmap_matched_median_log2tpm)
        and depmap_matched_median_log2tpm >= PURE_TUMOR_EXPR_LOG2P1_THR
    )
    pure_low = (
        (not np.isfinite(depmap_matched_median_log2tpm))
        or depmap_matched_median_log2tpm < PURE_TUMOR_LOW_LOG2P1_THR
    )

    if (
        r_caf >= COMPARTMENT_CAF_RHO_THR
        and (r_caf > r_imm + COMPARTMENT_DIFF_MARGIN or r_imm < COMPARTMENT_IMMUNE_RHO_THR)
        and (pure_low or r_caf >= COMPARTMENT_CAF_HIGH_RHO_THR)
    ):
        return "caf_stroma_enriched"

    if (
        r_imm >= COMPARTMENT_IMMUNE_RHO_THR
        and (r_imm > r_caf + COMPARTMENT_DIFF_MARGIN or r_caf < COMPARTMENT_CAF_RHO_THR)
        and (pure_low or r_imm >= COMPARTMENT_IMMUNE_HIGH_RHO_THR)
    ):
        return "immune_microenv_enriched"

    if (
        pure_high
        and r_caf < COMPARTMENT_TUMOR_INTRINSIC_MAX_RHO
        and r_imm < COMPARTMENT_TUMOR_INTRINSIC_MAX_RHO
    ):
        return "putative_tumor_intrinsic"

    return "mixed"


def evaluate_adc_cart_eligibility(
    antigen_modality_class: str,
    therapeutic_window_tier: str,
    compartment_class: str = "indeterminate",
) -> dict[str, bool]:
    """Separate computational primary screen-pass flags for ADC vs CAR-T.

    IMPORTANT: All flags represent **computational primary screen pass only**
    (`extracellular_access_verified=False`), NOT validated clinical/experimental eligibility:
      - `adc_primary_screen_pass`: `canonical_surface_antigen` AND `therapeutic_window_tier != 'High_Vital_Organ_Risk'`.
      - `cart_primary_screen_pass`: stricter `canonical_surface_antigen` AND `therapeutic_window_tier == 'Favorable'`.
      - `cart_tumor_intrinsic_screen_pass`: `cart_primary_screen_pass` AND
        `compartment_class == 'putative_tumor_intrinsic'` (explicitly separates CAF/stroma-enriched
        targets such as `ADAM12` from direct tumor-cell-intrinsic CAR-T screen candidates).
    """
    is_canon = str(antigen_modality_class) == "canonical_surface_antigen"
    tier = str(therapeutic_window_tier)
    adc_pass = bool(is_canon and tier in {"Favorable", "Moderate_Caution"})
    cart_pass = bool(is_canon and tier == "Favorable")
    cart_ti_pass = bool(cart_pass and str(compartment_class) == "putative_tumor_intrinsic")
    return {
        "adc_primary_screen_pass": adc_pass,
        "cart_primary_screen_pass": cart_pass,
        "cart_tumor_intrinsic_screen_pass": cart_ti_pass,
    }


# ---------------------------------------------------------------------------
# Part B Full Table Builder (DepMap + GTEx v10 + HPA IHC + Patient Tumors)
# ---------------------------------------------------------------------------


def build_part_b_surfaceome_table(
    screen_df: pd.DataFrame,
    hpa_ihc_summary: pd.DataFrame,
    tcga_expr: pd.DataFrame | None,
    tcga_clin: pd.DataFrame | None,
    target_os_expr: pd.DataFrame | None,
    target_os_clin: pd.DataFrame | None,
    *,
    patient_panel_genes: set[str] | None = None,
) -> pd.DataFrame:
    """Enrich screened surfaceome table with HPA IHC window tiers and patient-tumor validation.

    Strictly enforces zero raw TCGA RSEM - GTEx TPM subtraction:
      - TCGA-SARC columns are exclusively within-TCGA-SARC subtype enrichment & prevalence.
      - TARGET-OS columns use matched log2(TPM+1) vs GTEx v10 log2(TPM+1) fold-change.
    """
    ihc_default = missing_ihc_defaults()

    # Select rows to emit in results/surfaceome_adc_cart_targets.csv:
    # all genes in the patient panel (if provided) + all 23 clinical positive controls
    # + top 100 DepMap-screened candidates so the CSV stays rich yet readable.
    keep_genes: set[str] = set(CLINICAL_POSITIVE_CONTROLS) & set(screen_df.index)
    if patient_panel_genes:
        keep_genes |= set(patient_panel_genes) & set(screen_df.index)
    keep_genes |= set(screen_df.head(150).index)
    df = screen_df.loc[sorted(keep_genes)].copy()

    # Pre-compute full TME signatures (leave-one-out applied only when gene is inside the signature).
    tcga_caf_full = (
        _compute_mean_z_signature(tcga_expr, SURFACEOME_TME_SIGNATURES["stromal_caf_ecm"])
        if tcga_expr is not None
        else None
    )
    tcga_imm_full = (
        _compute_mean_z_signature(tcga_expr, SURFACEOME_TME_SIGNATURES["immune_composite"])
        if tcga_expr is not None
        else None
    )
    os_caf_full = (
        _compute_mean_z_signature(target_os_expr, SURFACEOME_TME_SIGNATURES["stromal_caf_ecm"])
        if target_os_expr is not None
        else None
    )
    os_imm_full = (
        _compute_mean_z_signature(target_os_expr, SURFACEOME_TME_SIGNATURES["immune_composite"])
        if target_os_expr is not None
        else None
    )
    caf_gene_set = set(SURFACEOME_TME_SIGNATURES["stromal_caf_ecm"])
    imm_gene_set = set(SURFACEOME_TME_SIGNATURES["immune_composite"])

    tcga_valid_subtypes: list[str] = []
    if tcga_clin is not None and "subtype" in tcga_clin.columns:
        vc = tcga_clin["subtype"].value_counts()
        tcga_valid_subtypes = sorted(vc[vc >= 5].index.tolist())

    enriched_rows: list[dict[str, Any]] = []
    for sym, row in df.iterrows():
        rec = row.to_dict()
        rec["gene_symbol"] = sym

        # Join HPA normal IHC (missing != safe).
        if sym in hpa_ihc_summary.index:
            irow = hpa_ihc_summary.loc[sym]
            for col in ihc_default:
                rec[col] = irow[col]
        else:
            rec.update(ihc_default)

        tier_info = classify_therapeutic_window_tier(
            vital_max_tpm=float(rec["vital_max_tpm"]) if pd.notna(rec["vital_max_tpm"]) else np.nan,
            vital_median_tpm=float(rec["vital_median_tpm"]) if pd.notna(rec["vital_median_tpm"]) else np.nan,
            hpa_vital_ihc_status=str(rec["hpa_vital_ihc_status"]),
            hpa_vital_max_level=str(rec["hpa_vital_max_level"]),
            hpa_vital_reliable_max_level=str(rec["hpa_vital_reliable_max_level"]),
            hpa_vital_n_organs_high=int(rec["hpa_vital_n_organs_high"]),
            hpa_vital_n_organs_measured=int(rec["hpa_vital_n_organs_measured"]),
            hpa_vital_all_core_organs_measured=bool(rec["hpa_vital_all_core_organs_measured"]),
            hpa_vital_strict_max_level=str(rec["hpa_vital_strict_max_level"]),
            hpa_vital_n_organs_strict_measured=int(rec["hpa_vital_n_organs_strict_measured"]),
            hpa_vital_strict_all_core_organs_measured=bool(rec["hpa_vital_strict_all_core_measured"]),
            hpa_vital_n_organs_strict_high=int(rec["hpa_vital_n_organs_strict_high"]),
        )
        rec.update(tier_info)

        # ---- TCGA-SARC within-cohort validation (ZERO RSEM-TPM subtraction!) ----
        in_tcga = tcga_expr is not None and sym in tcga_expr.columns
        rec["tcga_sarc_measured"] = bool(in_tcga)
        if in_tcga:
            gv = tcga_expr[sym].to_numpy(dtype=np.float64)
            finite_gv = gv[np.isfinite(gv)]
            cohort_med = float(np.median(finite_gv)) if finite_gv.size else np.nan
            cohort_q75 = float(np.quantile(finite_gv, 0.75)) if finite_gv.size else np.nan
            rec["tcga_sarc_n_patients"] = int(finite_gv.size)
            rec["tcga_sarc_cohort_median_log2rsem"] = cohort_med
            rec["tcga_sarc_cohort_q75_log2rsem"] = cohort_q75

            best_st = "missing"
            best_st_med = -np.inf
            best_pct_med = np.nan
            best_pct_q75 = np.nan
            for st_name in tcga_valid_subtypes:
                idx = tcga_clin.index[tcga_clin["subtype"] == st_name]
                sv = tcga_expr.loc[idx, sym].to_numpy(dtype=np.float64)
                sv = sv[np.isfinite(sv)]
                if sv.size < 5:
                    continue
                med_s = float(np.median(sv))
                if med_s > best_st_med:
                    best_st_med = med_s
                    best_st = st_name
                    best_pct_med = float(100.0 * np.mean(sv > cohort_med)) if np.isfinite(cohort_med) else np.nan
                    best_pct_q75 = float(100.0 * np.mean(sv > cohort_q75)) if np.isfinite(cohort_q75) else np.nan

            if best_st != "missing" and np.isfinite(best_st_med):
                rec["tcga_sarc_best_subtype"] = best_st
                rec["tcga_sarc_best_subtype_median_log2rsem"] = best_st_med
                rec["tcga_sarc_best_subtype_enrichment_log2"] = best_st_med - cohort_med
                rec["tcga_sarc_best_subtype_pct_gt_cohort_median"] = best_pct_med
                rec["tcga_sarc_best_subtype_pct_gt_cohort_q75"] = best_pct_q75
            else:
                rec["tcga_sarc_best_subtype"] = "missing"
                rec["tcga_sarc_best_subtype_median_log2rsem"] = np.nan
                rec["tcga_sarc_best_subtype_enrichment_log2"] = np.nan
                rec["tcga_sarc_best_subtype_pct_gt_cohort_median"] = np.nan
                rec["tcga_sarc_best_subtype_pct_gt_cohort_q75"] = np.nan

            # Leave-one-out TME correlations in TCGA-SARC.
            caf_sig = (
                _compute_mean_z_signature(tcga_expr, SURFACEOME_TME_SIGNATURES["stromal_caf_ecm"], exclude_gene=sym)
                if sym in caf_gene_set
                else tcga_caf_full
            )
            imm_sig = (
                _compute_mean_z_signature(tcga_expr, SURFACEOME_TME_SIGNATURES["immune_composite"], exclude_gene=sym)
                if sym in imm_gene_set
                else tcga_imm_full
            )
            _, rho_caf_t, _, _, p_caf_t = _spearman_fisher_ci95(gv, caf_sig.to_numpy(dtype=np.float64))
            _, rho_imm_t, _, _, p_imm_t = _spearman_fisher_ci95(gv, imm_sig.to_numpy(dtype=np.float64))
            rec["tcga_sarc_rho_caf"] = rho_caf_t
            rec["tcga_sarc_p_caf"] = p_caf_t
            rec["tcga_sarc_rho_immune"] = rho_imm_t
            rec["tcga_sarc_p_immune"] = p_imm_t
        else:
            rec["tcga_sarc_n_patients"] = 0
            rec["tcga_sarc_cohort_median_log2rsem"] = np.nan
            rec["tcga_sarc_cohort_q75_log2rsem"] = np.nan
            rec["tcga_sarc_best_subtype"] = "missing"
            rec["tcga_sarc_best_subtype_median_log2rsem"] = np.nan
            rec["tcga_sarc_best_subtype_enrichment_log2"] = np.nan
            rec["tcga_sarc_best_subtype_pct_gt_cohort_median"] = np.nan
            rec["tcga_sarc_best_subtype_pct_gt_cohort_q75"] = np.nan
            rec["tcga_sarc_rho_caf"] = np.nan
            rec["tcga_sarc_p_caf"] = np.nan
            rec["tcga_sarc_rho_immune"] = np.nan
            rec["tcga_sarc_p_immune"] = np.nan

        # ---- TARGET-OS matched log2(TPM+1) validation vs GTEx v10 TPM ----
        in_os = target_os_expr is not None and sym in target_os_expr.columns
        rec["target_os_measured"] = bool(in_os)
        if in_os:
            ov = target_os_expr[sym].to_numpy(dtype=np.float64)
            finite_ov = ov[np.isfinite(ov)]
            os_med = float(np.median(finite_ov)) if finite_ov.size else np.nan
            os_q75 = float(np.quantile(finite_ov, 0.75)) if finite_ov.size else np.nan
            os_pct10 = float(100.0 * np.mean(finite_ov >= np.log2(10.0 + 1.0))) if finite_ov.size else np.nan
            vmax_l2 = _log2p1(float(rec["vital_max_tpm"])) if pd.notna(rec["vital_max_tpm"]) else np.nan
            vmed_l2 = _log2p1(float(rec["vital_median_tpm"])) if pd.notna(rec["vital_median_tpm"]) else np.nan
            rec["target_os_n_patients"] = int(finite_ov.size)
            rec["target_os_median_log2tpm"] = os_med
            rec["target_os_q75_log2tpm"] = os_q75
            rec["target_os_pct_tpm_ge_10"] = os_pct10
            rec["target_os_log2_tpm_p1_diff_vs_vital_max"] = (
                os_med - vmax_l2 if np.isfinite(os_med) and np.isfinite(vmax_l2) else np.nan
            )
            rec["target_os_log2_tpm_p1_diff_vs_vital_median"] = (
                os_med - vmed_l2 if np.isfinite(os_med) and np.isfinite(vmed_l2) else np.nan
            )

            os_caf_sig = (
                _compute_mean_z_signature(target_os_expr, SURFACEOME_TME_SIGNATURES["stromal_caf_ecm"], exclude_gene=sym)
                if sym in caf_gene_set
                else os_caf_full
            )
            os_imm_sig = (
                _compute_mean_z_signature(target_os_expr, SURFACEOME_TME_SIGNATURES["immune_composite"], exclude_gene=sym)
                if sym in imm_gene_set
                else os_imm_full
            )
            _, rho_caf_o, _, _, p_caf_o = _spearman_fisher_ci95(ov, os_caf_sig.to_numpy(dtype=np.float64))
            _, rho_imm_o, _, _, p_imm_o = _spearman_fisher_ci95(ov, os_imm_sig.to_numpy(dtype=np.float64))
            rec["target_os_rho_caf"] = rho_caf_o
            rec["target_os_p_caf"] = p_caf_o
            rec["target_os_rho_immune"] = rho_imm_o
            rec["target_os_p_immune"] = p_imm_o
        else:
            rec["target_os_n_patients"] = 0
            rec["target_os_median_log2tpm"] = np.nan
            rec["target_os_q75_log2tpm"] = np.nan
            rec["target_os_pct_tpm_ge_10"] = np.nan
            rec["target_os_log2_tpm_p1_diff_vs_vital_max"] = np.nan
            rec["target_os_log2_tpm_p1_diff_vs_vital_median"] = np.nan
            rec["target_os_rho_caf"] = np.nan
            rec["target_os_p_caf"] = np.nan
            rec["target_os_rho_immune"] = np.nan
            rec["target_os_p_immune"] = np.nan

        # ---- Matched-subtype DepMap comparison & separate TCGA / TARGET-OS compartment classes ----
        tcga_best_st = str(rec["tcga_sarc_best_subtype"])
        if in_tcga and tcga_best_st in TCGA_TO_DEPMAP_SUBTYPE:
            mapped = TCGA_TO_DEPMAP_SUBTYPE[tcga_best_st]
            rec["tcga_matched_depmap_subtype"] = mapped
            if mapped == "pan_sarcoma_proxy_for_MFS":
                tcga_dm_med = (
                    float(rec["depmap_pan_sarcoma_median_log2tpm"])
                    if pd.notna(rec["depmap_pan_sarcoma_median_log2tpm"])
                    else np.nan
                )
            else:
                col_k = f"depmap_median_log2tpm_{mapped.lower()}"
                tcga_dm_med = float(rec[col_k]) if (col_k in rec and pd.notna(rec[col_k])) else np.nan
        else:
            rec["tcga_matched_depmap_subtype"] = "none"
            tcga_dm_med = np.nan
        rec["tcga_matched_depmap_median_log2tpm"] = tcga_dm_med

        rec["tcga_compartment_class"] = classify_compartment(
            depmap_matched_median_log2tpm=tcga_dm_med,
            rho_caf=float(rec["tcga_sarc_rho_caf"]) if pd.notna(rec["tcga_sarc_rho_caf"]) else np.nan,
            rho_immune=float(rec["tcga_sarc_rho_immune"]) if pd.notna(rec["tcga_sarc_rho_immune"]) else np.nan,
            patient_measured=bool(in_tcga),
        )

        os_dm_med = (
            float(rec["depmap_median_log2tpm_os"])
            if ("depmap_median_log2tpm_os" in rec and pd.notna(rec["depmap_median_log2tpm_os"]))
            else np.nan
        )
        rec["target_os_compartment_class"] = classify_compartment(
            depmap_matched_median_log2tpm=os_dm_med,
            rho_caf=float(rec["target_os_rho_caf"]) if pd.notna(rec["target_os_rho_caf"]) else np.nan,
            rho_immune=float(rec["target_os_rho_immune"]) if pd.notna(rec["target_os_rho_immune"]) else np.nan,
            patient_measured=bool(in_os),
        )

        # Primary compartment uses TCGA-SARC when measured (n=251 multi-subtype), else TARGET-OS.
        if in_tcga:
            rec["compartment_source"] = "TCGA-SARC"
            rec["compartment_class"] = rec["tcga_compartment_class"]
        elif in_os:
            rec["compartment_source"] = "TARGET-OS"
            rec["compartment_class"] = rec["target_os_compartment_class"]
        else:
            rec["compartment_source"] = "none"
            rec["compartment_class"] = "not_in_patient_panel"

        # Strict panel-presence flag (NOT validation claim) + quantitative matched-subtype expression check.
        rec["patient_measured"] = bool(in_tcga or in_os)
        tcga_gt_med = bool(
            in_tcga
            and pd.notna(rec["tcga_sarc_best_subtype_median_log2rsem"])
            and pd.notna(rec["tcga_sarc_cohort_median_log2rsem"])
            and float(rec["tcga_sarc_best_subtype_median_log2rsem"]) > float(rec["tcga_sarc_cohort_median_log2rsem"])
        )
        tcga_gt_q75 = bool(
            in_tcga
            and pd.notna(rec["tcga_sarc_best_subtype_median_log2rsem"])
            and pd.notna(rec["tcga_sarc_cohort_q75_log2rsem"])
            and float(rec["tcga_sarc_best_subtype_median_log2rsem"]) > float(rec["tcga_sarc_cohort_q75_log2rsem"])
        )
        os_expr_ge5 = bool(
            in_os
            and pd.notna(rec["target_os_median_log2tpm"])
            and float(rec["target_os_median_log2tpm"]) >= PURE_TUMOR_EXPR_LOG2P1_THR
        )
        rec["tcga_matched_subtype_gt_cohort_median"] = tcga_gt_med
        rec["tcga_matched_subtype_gt_cohort_q75"] = tcga_gt_q75
        rec["patient_expressed_in_matched_subtype"] = bool(tcga_gt_med or os_expr_ge5)

        # Separate ADC vs CAR-T computational primary screen-pass flags & literature epitope notes.
        elig = evaluate_adc_cart_eligibility(
            antigen_modality_class=str(rec.get("antigen_modality_class", "noncanonical_or_intracellular")),
            therapeutic_window_tier=str(rec["therapeutic_window_tier"]),
            compartment_class=str(rec["compartment_class"]),
        )
        rec.update(elig)
        rec["extracellular_access_verified"] = False
        rec["special_literature_epitope_note"] = SPECIAL_LITERATURE_EPITOPE_NOTES.get(sym, "")

        rec["platform_note"] = (
            "TCGA-SARC=within-cohort log2(RSEM+1) enrichment only; "
            "TARGET-OS & DepMap=matched pseudocount log2_tpm_p1_diff vs GTEx v10 TPM "
            "(NOT formal DE fold change)"
        )
        enriched_rows.append(rec)

    out_df = pd.DataFrame(enriched_rows)
    tier_order = {"Favorable": 0, "Moderate_Caution": 1, "High_Vital_Organ_Risk": 2}
    comp_order = {
        "putative_tumor_intrinsic": 0,
        "caf_stroma_enriched": 1,
        "mixed": 2,
        "immune_microenv_enriched": 3,
        "indeterminate": 4,
        "not_in_patient_panel": 5,
    }
    out_df["_t"] = out_df["therapeutic_window_tier"].map(tier_order).fillna(3)
    out_df["_c"] = out_df["compartment_class"].map(comp_order).fillna(6)
    out_df = out_df.sort_values(
        ["patient_measured", "adc_primary_screen_pass", "_c", "_t", "depmap_surface_screen_score"],
        ascending=[False, False, True, True, False],
        na_position="last",
    ).drop(columns=["_t", "_c"]).reset_index(drop=True)
    return _sanitize_finite_df(out_df)


# ---------------------------------------------------------------------------
# Visualization (300 dpi Multi-Panel, Zero-Overlap Layout)
# ---------------------------------------------------------------------------


def render_summary_figure(
    part_a: pd.DataFrame,
    part_b: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Create a 3-panel publication-quality 300 dpi summary figure with zero label overlap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(18.5, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.15], wspace=0.33, left=0.095, right=0.985, top=0.84, bottom=0.14)

    tier_colors = {
        "Favorable": "#1b9e77",
        "Moderate_Caution": "#d95f02",
        "High_Vital_Organ_Risk": "#c0392b",
    }
    comp_colors = {
        "putative_tumor_intrinsic": "#2166ac",
        "caf_stroma_enriched": "#d6604d",
        "immune_microenv_enriched": "#762a83",
        "mixed": "#878787",
        "indeterminate": "#bdbdbd",
    }

    # --- Panel A: Key Sarcoma Dependencies Vital-Organ RNA (Heatmap across 9 vital organ groups) ---
    ax_a = fig.add_subplot(gs[0, 0])
    cur = part_a[part_a["is_curated_key_dependency"]].copy()
    cur = cur.sort_values("vital_max_tpm", ascending=True)
    org_cols = [
        ("Heart", "gtex_heart_max_tpm"),
        ("Brain", "gtex_brain_max_tpm"),
        ("Kidney", "gtex_kidney_max_tpm"),
        ("Liver", "gtex_liver_tpm"),
        ("Lung", "gtex_lung_tpm"),
        ("Blood", "gtex_whole_blood_tpm"),
        ("Spleen", "gtex_spleen_tpm"),
        ("Nerve", "gtex_nerve_tibial_tpm"),
        ("Pancreas", "gtex_pancreas_tpm"),
    ]
    mat = np.log2(np.clip(cur[[c for _, c in org_cols]].to_numpy(dtype=np.float64), 0.0, None) + 1.0)
    im = ax_a.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=8.5)
    ax_a.set_yticks(np.arange(len(cur)))
    ylabels = []
    ihc_short = {
        "High": "High",
        "Medium": "Med",
        "Low": "Low",
        "Not detected": "ND",
        "Ascending": "Asc",
        "Descending": "Desc",
    }
    for _, r in cur.iterrows():
        if r["hpa_vital_ihc_status"] != "measured":
            ihc_tag = "IHC:unmeas"
        else:
            raw_l = str(r["hpa_vital_max_level"])
            ihc_tag = f"IHC:{ihc_short.get(raw_l, raw_l)}"
        ylabels.append(f"{r['gene_symbol']} ({ihc_tag})")
    ax_a.set_yticklabels(ylabels, fontsize=7.8)
    ax_a.set_xticks(np.arange(len(org_cols)))
    ax_a.set_xticklabels([k for k, _ in org_cols], rotation=35, ha="right", fontsize=8.0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                txt_color = "white" if val >= 5.2 else "#222222"
                raw_tpm = cur.iloc[i][org_cols[j][1]]
                lbl = f"{raw_tpm:.0f}" if raw_tpm >= 10 else f"{raw_tpm:.1f}"
                ax_a.text(j, i, lbl, ha="center", va="center", fontsize=6.0, color=txt_color)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.042, pad=0.025)
    cbar.set_label("GTEx v10 log2(TPM + 1)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)
    ax_a.set_title("A. Key Sarcoma Dependencies\nGTEx v10 Vital-Organ Median TPM", fontsize=10.5, fontweight="bold", pad=10)

    # --- Panel B: ADC/CAR-T Surfaceome Window Scatter (DepMap Tumor vs GTEx v10 Vital Max) ---
    ax_b = fig.add_subplot(gs[0, 1])
    b_plot = part_b[part_b["patient_measured"]].copy()
    x_val = np.log2(np.clip(b_plot["vital_max_tpm"].to_numpy(dtype=np.float64), 0.0, None) + 1.0)
    y_val = b_plot["depmap_best_subtype_median_log2tpm"].to_numpy(dtype=np.float64)
    for c_cls in ("indeterminate", "mixed", "immune_microenv_enriched", "caf_stroma_enriched", "putative_tumor_intrinsic"):
        m = (b_plot["compartment_class"] == c_cls).to_numpy()
        if not np.any(m):
            continue
        is_ctrl = b_plot["is_clinical_positive_control"].to_numpy()
        ax_b.scatter(
            x_val[m & ~is_ctrl],
            y_val[m & ~is_ctrl],
            s=28,
            alpha=0.72,
            color=comp_colors[c_cls],
            edgecolors="none",
            label=c_cls.replace("_", " "),
        )
        ax_b.scatter(
            x_val[m & is_ctrl],
            y_val[m & is_ctrl],
            s=62,
            alpha=0.95,
            color=comp_colors[c_cls],
            edgecolors="black",
            linewidths=0.9,
            marker="^",
        )
    # Reference diagonal (log2FC = 0) and threshold lines (vital max = 5 TPM).
    ax_b.plot([0, 9], [0, 9], linestyle="--", color="#555555", linewidth=0.9, alpha=0.7, label="Tumor = Vital Max")
    ax_b.axvline(np.log2(5.0 + 1.0), linestyle=":", color="#c0392b", linewidth=0.9, alpha=0.75)
    ax_b.axhline(np.log2(10.0 + 1.0), linestyle=":", color="#1b9e77", linewidth=0.9, alpha=0.75)
    ax_b.set_xlim(-0.2, 8.8)
    ax_b.set_ylim(-0.2, 10.6)
    ax_b.set_xlabel("GTEx v10 Vital-Organ Max log2(TPM + 1)", fontsize=9.0)
    ax_b.set_ylabel("DepMap Best Sarcoma Subtype Median log2(TPM + 1)", fontsize=9.0)
    ax_b.set_title("B. Surfaceome Therapeutic Window\n(Triangles = Clinical Positive Controls)", fontsize=10.5, fontweight="bold", pad=10)
    ax_b.grid(True, alpha=0.22)
    ax_b.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.9)

    # Curated non-overlapping offsets in data coordinates for crisp zero-overlap readability.
    manual_b_offsets: dict[str, tuple[float, float]] = {
        "UGT3A2": (0.28, 0.35),
        "PRAME": (0.36, -0.12),
        "SERF1A": (0.25, 0.30),
        "MAGED4B": (0.25, -0.38),
        "LRRC15": (0.12, -0.58),
        "GPC2": (0.15, 0.48),
        "FAP": (0.15, 0.52),
        "FZD10": (0.22, -0.32),
        "CD276": (-0.98, 0.46),
        "B4GALNT1": (-1.52, 0.55),
        "FGFR4": (0.18, 0.58),
        "TFRC": (0.32, -0.92),
        "CD248": (0.20, 0.42),
        "ROR2": (-0.28, -0.68),
        "SLC7A11": (0.20, 0.42),
        "DLL3": (0.22, -0.50),
        "GPC3": (-0.55, -0.62),
        "CD99": (-1.10, -0.42),
    }
    label_candidates = list(manual_b_offsets.keys())
    lbl_df = b_plot[b_plot["gene_symbol"].isin(label_candidates)].copy()
    for _, r in lbl_df.iterrows():
        sym = str(r["gene_symbol"])
        px = float(np.log2(max(float(r["vital_max_tpm"]), 0.0) + 1.0)) if pd.notna(r["vital_max_tpm"]) else np.nan
        py = float(r["depmap_best_subtype_median_log2tpm"]) if pd.notna(r["depmap_best_subtype_median_log2tpm"]) else np.nan
        if not (np.isfinite(px) and np.isfinite(py)):
            continue
        dx, dy = manual_b_offsets[sym]
        tx = float(np.clip(px + dx, 0.02, 7.60))
        ty = float(np.clip(py + dy, 0.15, 10.20))
        ax_b.annotate(
            sym,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.8,
            fontweight="bold" if bool(r["is_clinical_positive_control"]) else "normal",
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.55, "alpha": 0.7},
            color="#111111",
        )

    # --- Panel C: TCGA-SARC Compartment Separation (CAF vs Immune Spearman rho) ---
    ax_c = fig.add_subplot(gs[0, 2])
    c_plot = part_b[part_b["tcga_sarc_measured"]].copy()
    rx = c_plot["tcga_sarc_rho_caf"].to_numpy(dtype=np.float64)
    ry = c_plot["tcga_sarc_rho_immune"].to_numpy(dtype=np.float64)
    for c_cls in ("indeterminate", "mixed", "immune_microenv_enriched", "caf_stroma_enriched", "putative_tumor_intrinsic"):
        m = (c_plot["compartment_class"] == c_cls).to_numpy()
        if not np.any(m):
            continue
        is_ctrl = c_plot["is_clinical_positive_control"].to_numpy()
        ax_c.scatter(
            rx[m & ~is_ctrl],
            ry[m & ~is_ctrl],
            s=28,
            alpha=0.72,
            color=comp_colors[c_cls],
            edgecolors="none",
            label=c_cls.replace("_", " "),
        )
        ax_c.scatter(
            rx[m & is_ctrl],
            ry[m & is_ctrl],
            s=62,
            alpha=0.95,
            color=comp_colors[c_cls],
            edgecolors="black",
            linewidths=0.9,
            marker="^",
        )
    ax_c.axvline(COMPARTMENT_CAF_RHO_THR, linestyle="--", color="#d6604d", linewidth=0.9, alpha=0.75)
    ax_c.axhline(COMPARTMENT_IMMUNE_RHO_THR, linestyle="--", color="#762a83", linewidth=0.9, alpha=0.75)
    ax_c.set_xlim(-0.75, 1.05)
    ax_c.set_ylim(-0.65, 1.00)
    ax_c.set_xlabel("TCGA-SARC Spearman rho vs `stromal_caf_ecm`", fontsize=9.0)
    ax_c.set_ylabel("TCGA-SARC Spearman rho vs `immune_composite`", fontsize=9.0)
    ax_c.set_title("C. Putative Tumor-Intrinsic vs TME\n(TCGA-SARC n=251, Leave-One-Out)", fontsize=10.5, fontweight="bold", pad=10)
    ax_c.grid(True, alpha=0.22)
    ax_c.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.9)

    manual_c_offsets: dict[str, tuple[float, float]] = {
        "ADAM12": (0.07, 0.06),
        "CD276": (0.10, 0.14),
        "FAP": (-0.20, 0.15),
        "LRRC15": (0.11, -0.02),
        "PDGFRA": (0.10, -0.10),
        "CD248": (-0.26, 0.03),
        "CD99": (-0.18, 0.15),
        "FGFR4": (-0.30, 0.15),
        "GPC3": (-0.42, 0.06),
        "FZD10": (-0.44, -0.05),
        "ROR2": (0.18, -0.02),
        "GPC2": (0.13, -0.16),
    }
    for _, r in c_plot[c_plot["gene_symbol"].isin(manual_c_offsets.keys())].iterrows():
        sym = str(r["gene_symbol"])
        px = float(r["tcga_sarc_rho_caf"]) if pd.notna(r["tcga_sarc_rho_caf"]) else np.nan
        py = float(r["tcga_sarc_rho_immune"]) if pd.notna(r["tcga_sarc_rho_immune"]) else np.nan
        if not (np.isfinite(px) and np.isfinite(py)):
            continue
        dx, dy = manual_c_offsets[sym]
        tx = float(np.clip(px + dx, -0.71, 0.80))
        ty = float(np.clip(py + dy, -0.60, 0.92))
        ax_c.annotate(
            sym,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.8,
            fontweight="bold" if bool(r["is_clinical_positive_control"]) else "normal",
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.55, "alpha": 0.7},
            color="#111111",
        )

    fig.suptitle(
        "Pillar 1: GTEx v10 + HPA Normal-Tissue Therapeutic Window & Sarcoma ADC/CAR-T Surfaceome  |  Research Use Only",
        fontsize=12.5,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def run_analyze_therapeutic_window(
    config: PipelineConfig,
    base_dir: Path,
    *,
    fetch_missing_cbioportal: bool = False,
) -> dict[str, Any]:
    """Run Pillar 1 GTEx v10 + HPA therapeutic window & ADC/CAR-T surfaceome analysis."""
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    proc_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    gtex_path = raw_dir / _resolve_raw_filename(config, "gtex_median_tpm", DEFAULT_GTEX_FILENAME)
    pa_path = raw_dir / _resolve_raw_filename(config, "hpa_proteinatlas", DEFAULT_HPA_PROTEINATLAS_FILENAME)
    ihc_path = raw_dir / _resolve_raw_filename(config, "hpa_normal_ihc", DEFAULT_HPA_NORMAL_IHC_FILENAME)
    sub_path = raw_dir / _resolve_raw_filename(config, "hpa_subcellular", DEFAULT_HPA_SUBCELLULAR_FILENAME)
    tcga_path = raw_dir / _resolve_raw_filename(config, "tcga_surfaceome_tarball", DEFAULT_TCGA_SURFACEOME_FILENAME)
    os_path = raw_dir / _resolve_raw_filename(config, "target_os_surfaceome_tarball", DEFAULT_TARGET_OS_SURFACEOME_FILENAME)
    model_path = raw_dir / _resolve_raw_filename(config, "model", "Model.csv")
    expr_path = raw_dir / _resolve_raw_filename(config, "omics_expression", "OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    ce_path = raw_dir / _resolve_raw_filename(config, "common_essentials", "CRISPRInferredCommonEssentials.csv")

    required_files = [gtex_path, pa_path, ihc_path, sub_path, model_path, expr_path]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required raw files for therapeutic_window analysis: {missing}")

    logger.info("Parsing GTEx v10 median TPM matrix: %s", gtex_path.name)
    gtex_df = parse_gtex_gct(gtex_path)
    gtex_summary = summarize_gtex_tissues(gtex_df)

    logger.info("Loading HPA surfaceome annotations...")
    hpa_surf = load_hpa_surfaceome_annotations(pa_path, sub_path)

    logger.info("Loading DepMap sarcoma expression across 8 subtypes (excluding ACH-001275 from OS)...")
    depmap_expr, subtype_models, depmap_qc = load_depmap_sarcoma_expression(model_path, expr_path)

    logger.info("Selecting Part A dependency genes & screening genome-wide surfaceome...")
    part_a_sources = select_part_a_genes(results_dir, ce_path, top_n_per_subtype=5)
    screen_df = screen_depmap_surfaceome(depmap_expr, subtype_models, hpa_surf, gtex_summary)
    panel_genes = select_surfaceome_cbioportal_panel(
        screen_df,
        part_a_genes=sorted(part_a_sources.keys()),
        max_total_genes=235,
    )

    if fetch_missing_cbioportal:
        if not tcga_path.exists():
            logger.info("Fetching byte-deterministic TCGA-SARC surfaceome tarball (%d genes)...", len(panel_genes))
            download_cbioportal_study_tarball(TCGA_SARC_STUDY_API_URL, tcga_path, panel_genes)
        if not os_path.exists():
            logger.info("Fetching byte-deterministic TARGET-OS surfaceome tarball (%d genes)...", len(panel_genes))
            download_cbioportal_study_tarball(TARGET_OS_STUDY_API_URL, os_path, panel_genes)

    tcga_expr = tcga_clin = target_os_expr = target_os_clin = None
    tcga_meta: dict[str, Any] = {"loaded": False}
    target_os_meta: dict[str, Any] = {"loaded": False}
    patient_panel_genes: set[str] = set()

    if tcga_path.exists():
        logger.info("Loading TCGA-SARC surfaceome cohort: %s", tcga_path.name)
        tcga_expr, tcga_clin, tcga_meta = load_tcga_sarc_surfaceome_bundle(tcga_path)
        tcga_meta["loaded"] = True
        patient_panel_genes |= set(tcga_expr.columns)
    if os_path.exists():
        logger.info("Loading TARGET-OS surfaceome cohort: %s", os_path.name)
        target_os_expr, target_os_clin, target_os_meta = load_target_os_surfaceome_bundle(os_path)
        target_os_meta["loaded"] = True
        patient_panel_genes |= set(target_os_expr.columns)

    # Load HPA normal IHC for all genes appearing in Part A or Part B candidate pool.
    ihc_target_genes = set(part_a_sources.keys()) | set(CLINICAL_POSITIVE_CONTROLS) | patient_panel_genes | set(screen_df.head(150).index)
    logger.info("Summarizing HPA normal-tissue IHC across %d target genes...", len(ihc_target_genes))
    hpa_ihc_summary = summarize_hpa_normal_ihc(ihc_path, target_genes=ihc_target_genes)

    # Build Part A & Part B tables.
    part_a_df = build_part_a_dependencies_table(part_a_sources, gtex_summary, hpa_ihc_summary, hpa_surf, results_dir)
    part_b_df = build_part_b_surfaceome_table(
        screen_df,
        hpa_ihc_summary,
        tcga_expr,
        tcga_clin,
        target_os_expr,
        target_os_clin,
        patient_panel_genes=patient_panel_genes if patient_panel_genes else None,
    )

    out_part_a = results_dir / "therapeutic_window_dependencies.csv"
    out_part_b = results_dir / "surfaceome_adc_cart_targets.csv"
    out_fig = results_dir / "therapeutic_window_summary.png"
    out_audit = proc_dir / "therapeutic_window_audit.json"

    part_a_df.to_csv(out_part_a, index=False)
    part_b_df.to_csv(out_part_b, index=False)
    render_summary_figure(part_a_df, part_b_df, out_fig)

    # Compute input SHA-256 provenance.
    input_files: dict[str, dict[str, Any]] = {}
    for label, path in [
        ("gtex_v10_median_tpm", gtex_path),
        ("hpa_proteinatlas", pa_path),
        ("hpa_normal_ihc", ihc_path),
        ("hpa_subcellular_location", sub_path),
        ("depmap_model", model_path),
        ("depmap_expression_log2tpm1", expr_path),
        ("tcga_sarc_surfaceome_tarball", tcga_path),
        ("target_os_surfaceome_tarball", os_path),
    ]:
        if path.exists():
            input_files[label] = {
                "filename": path.name,
                "size_bytes": int(path.stat().st_size),
                "sha256": compute_sha256(path),
            }
        else:
            input_files[label] = {"filename": path.name, "present": False}

    # Positive control recovery summary.
    pos_df = part_b_df[part_b_df["is_clinical_positive_control"]]
    strict_pos_recovered = int(pos_df["in_strict_hpa_surfaceome"].fillna(False).sum())
    val_pm_pos = int((pos_df["surface_evidence_tier"] == "validated_plasma_membrane").sum())
    pred_only_pos = int((pos_df["surface_evidence_tier"] == "predicted_membrane_only").sum())
    not_hpa_pos = sorted(
        pos_df.loc[~pos_df["in_strict_hpa_surfaceome"].fillna(False), "gene_symbol"].tolist()
    )

    # GPX4 spotlight summary.
    gpx4_row = part_a_df[part_a_df["gene_symbol"] == "GPX4"]
    gpx4_summary: dict[str, Any] = {}
    if not gpx4_row.empty:
        gr = gpx4_row.iloc[0]
        gpx4_summary = {
            "vital_max_tpm": float(gr["vital_max_tpm"]),
            "vital_max_organ": str(gr["vital_max_organ"]),
            "vital_median_tpm": float(gr["vital_median_tpm"]),
            "liver_hepatocyte_tpm": float(gr["gtex_liver_hepatocyte_tpm"]) if pd.notna(gr["gtex_liver_hepatocyte_tpm"]) else None,
            "pancreas_islets_tpm": float(gr["gtex_pancreas_islets_tpm"]) if pd.notna(gr["gtex_pancreas_islets_tpm"]) else None,
            "hpa_vital_max_level": str(gr["hpa_vital_max_level"]),
            "hpa_vital_max_reliability": str(gr["hpa_vital_max_reliability"]),
            "therapeutic_window_tier": str(gr["therapeutic_window_tier"]),
        }

    # Top putative tumor-intrinsic (canonical vs all) & CAF-stroma targets.
    top_ti = (
        part_b_df[part_b_df["patient_measured"] & (part_b_df["compartment_class"] == "putative_tumor_intrinsic")]
        .sort_values(
            ["adc_primary_screen_pass", "therapeutic_window_tier", "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max"],
            ascending=[False, True, False],
        )
        .head(12)[
            [
                "gene_symbol",
                "depmap_best_subtype",
                "depmap_best_subtype_median_log2tpm",
                "vital_max_tpm",
                "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max",
                "therapeutic_window_tier",
                "therapeutic_window_tier_strict_ihc",
                "surface_evidence_tier",
                "antigen_modality_class",
                "adc_primary_screen_pass",
                "cart_primary_screen_pass",
                "cart_tumor_intrinsic_screen_pass",
                "extracellular_access_verified",
                "patient_expressed_in_matched_subtype",
                "tcga_sarc_rho_caf",
                "tcga_sarc_rho_immune",
                "is_clinical_positive_control",
            ]
        ]
        .to_dict(orient="records")
    )
    top_caf = (
        part_b_df[part_b_df["patient_measured"] & (part_b_df["compartment_class"] == "caf_stroma_enriched")]
        .sort_values("tcga_sarc_rho_caf", ascending=False)
        .head(10)[
            [
                "gene_symbol",
                "depmap_best_subtype",
                "vital_max_tpm",
                "therapeutic_window_tier",
                "therapeutic_window_tier_strict_ihc",
                "surface_evidence_tier",
                "antigen_modality_class",
                "adc_primary_screen_pass",
                "cart_primary_screen_pass",
                "cart_tumor_intrinsic_screen_pass",
                "tcga_sarc_rho_caf",
                "tcga_sarc_rho_immune",
                "is_clinical_positive_control",
            ]
        ]
        .to_dict(orient="records")
    )
    adc_pass_df = part_b_df[part_b_df["adc_primary_screen_pass"]]

    audit: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_use_only": True,
        "regulatory_disclaimer": "Research Use Only. Not intended for clinical diagnosis, prognosis, or treatment selection.",
        "inputs": input_files,
        "outputs": {
            "dependencies_csv": str(out_part_a.relative_to(base_dir)),
            "surfaceome_csv": str(out_part_b.relative_to(base_dir)),
            "summary_figure_png": str(out_fig.relative_to(base_dir)),
            "audit_json": str(out_audit.relative_to(base_dir)),
        },
        "thresholds": {
            "rna_high_max_tpm": RNA_HIGH_MAX_TPM,
            "rna_high_median_tpm": RNA_HIGH_MEDIAN_TPM,
            "rna_mod_max_tpm": RNA_MOD_MAX_TPM,
            "rna_mod_median_tpm": RNA_MOD_MEDIAN_TPM,
            "pure_tumor_expr_tpm": PURE_TUMOR_EXPR_TPM_THR,
            "pure_tumor_low_tpm": PURE_TUMOR_LOW_TPM_THR,
            "compartment_caf_rho_thr": COMPARTMENT_CAF_RHO_THR,
            "compartment_caf_high_rho_thr": COMPARTMENT_CAF_HIGH_RHO_THR,
            "compartment_immune_rho_thr": COMPARTMENT_IMMUNE_RHO_THR,
            "compartment_immune_high_rho_thr": COMPARTMENT_IMMUNE_HIGH_RHO_THR,
            "compartment_tumor_intrinsic_max_rho": COMPARTMENT_TUMOR_INTRINSIC_MAX_RHO,
        },
        "gtex_v10": {
            "n_genes": int(len(gtex_df)),
            "n_tissues_total": int(gtex_df.shape[1]),
            "vital_organ_groups": {k: list(v) for k, v in GTEX_VITAL_ORGAN_GROUPS.items()},
            "v10_celltype_vital_cols": dict(GTEX_V10_CELLTYPE_VITAL_COLS),
            "excluded_cell_line_cols": list(GTEX_EXCLUDED_CELL_LINE_COLS),
        },
        "hpa": {
            "surfaceome_counts": {
                "validated_plasma_membrane": int((hpa_surf["surface_evidence_tier"] == "validated_plasma_membrane").sum()),
                "predicted_membrane_only": int((hpa_surf["surface_evidence_tier"] == "predicted_membrane_only").sum()),
                "uncertain_pm_only": int((hpa_surf["surface_evidence_tier"] == "uncertain_pm_only").sum()),
                "total_strict_surfaceome": int(hpa_surf["in_strict_hpa_surfaceome"].sum()),
            },
            "antigen_modality_counts_all_hpa": {
                str(k): int(v) for k, v in hpa_surf["antigen_modality_class"].value_counts().items()
            },
            "pm_reliability_policy": (
                "HPA 'Uncertain' plasma membrane localization is STRICTLY excluded from "
                "`validated_plasma_membrane` (only Enhanced/Supported/Approved qualify)."
            ),
            "required_core_ihc_organs": sorted(REQUIRED_CORE_IHC_ORGANS),
            "min_ihc_organs_for_favorable": MIN_IHC_ORGANS_FOR_FAVORABLE,
            "vital_organ_ihc_map": dict(HPA_VITAL_ORGAN_MAP),
            "ihc_mapping_notes": (
                "HPA normal IHC uses Bone marrow as hematologic proxy for Whole Blood; "
                "peripheral nerve (Nerve_Tibial) is absent from HPA normal IHC."
            ),
            "missing_ihc_policy": _MISSING_IHC_RULE,
        },
        "depmap_qc": depmap_qc,
        "patient_cohorts": {
            "tcga_sarc": tcga_meta,
            "target_os": target_os_meta,
            "surfaceome_panel_size": int(len(panel_genes)),
            "cross_platform_rule": _CROSS_PLATFORM_RULE,
        },
        "part_a_summary": {
            "n_dependencies_evaluated": int(len(part_a_df)),
            "n_curated_key_dependencies": int(part_a_df["is_curated_key_dependency"].sum()),
            "window_tier_counts": {
                str(k): int(v) for k, v in part_a_df["therapeutic_window_tier"].value_counts().items()
            },
            "window_tier_strict_ihc_counts": {
                str(k): int(v) for k, v in part_a_df["therapeutic_window_tier_strict_ihc"].value_counts().items()
            },
            "n_ihc_missing": int((part_a_df["hpa_vital_ihc_status"] != "measured").sum()),
            "n_partial_ihc_coverage": int(part_a_df["partial_ihc_coverage"].sum()),
            "gpx4_vital_organ_risk": gpx4_summary,
            "biological_caveats": [_BIOLOGICAL_CAVEAT_FXN],
        },
        "part_b_summary": {
            "n_genome_wide_surfaceome_screened": int(len(screen_df)),
            "n_reported_candidates": int(len(part_b_df)),
            "n_patient_measured": int(part_b_df["patient_measured"].sum()),
            "n_patient_expressed_in_matched_subtype": int(part_b_df["patient_expressed_in_matched_subtype"].sum()),
            "compartment_counts": {
                str(k): int(v) for k, v in part_b_df["compartment_class"].value_counts().items()
            },
            "tcga_compartment_counts": {
                str(k): int(v) for k, v in part_b_df["tcga_compartment_class"].value_counts().items()
            },
            "target_os_compartment_counts": {
                str(k): int(v) for k, v in part_b_df["target_os_compartment_class"].value_counts().items()
            },
            "antigen_modality_counts": {
                str(k): int(v) for k, v in part_b_df["antigen_modality_class"].value_counts().items()
            },
            "n_adc_primary_pass": int(part_b_df["adc_primary_screen_pass"].sum()),
            "n_adc_pass_patient_unmeasured": int((~adc_pass_df["patient_measured"]).sum()),
            "n_adc_pass_ihc_unmeasured": int((adc_pass_df["hpa_vital_ihc_status"] != "measured").sum()),
            "n_cart_primary_pass": int(part_b_df["cart_primary_screen_pass"].sum()),
            "n_cart_tumor_intrinsic_pass": int(part_b_df["cart_tumor_intrinsic_screen_pass"].sum()),
            "n_mfs_pan_sarcoma_proxy_rows": int((part_b_df["tcga_matched_depmap_subtype"] == "pan_sarcoma_proxy_for_MFS").sum()),
            "screen_pass_policy": (
                "`adc_primary_screen_pass`, `cart_primary_screen_pass`, and "
                "`cart_tumor_intrinsic_screen_pass` indicate **computational primary screen pass only** "
                "(`extracellular_access_verified=False`), NOT validated experimental or clinical eligibility. "
                "`cart_tumor_intrinsic_screen_pass` additionally requires "
                "`compartment_class == 'putative_tumor_intrinsic'`, distinguishing CAF/stroma-enriched "
                "candidates such as `ADAM12` from direct tumor-cell-intrinsic CAR-T targets."
            ),
            "n_extracellular_access_verified": int(part_b_df["extracellular_access_verified"].sum()),
            "window_tier_counts": {
                str(k): int(v) for k, v in part_b_df["therapeutic_window_tier"].value_counts().items()
            },
            "window_tier_strict_ihc_counts": {
                str(k): int(v) for k, v in part_b_df["therapeutic_window_tier_strict_ihc"].value_counts().items()
            },
            "expression_ratio_note": (
                "`log2_tpm_p1_diff` columns represent matched pseudocount expression ratios "
                "`log2(TPM_tumor + 1) - log2(TPM_normal + 1)`, NOT formal differential-expression fold changes."
            ),
            "positive_controls": {
                "n_total": int(len(CLINICAL_POSITIVE_CONTROLS)),
                "n_tracked_in_output": int(len(pos_df)),
                "n_in_strict_hpa_surfaceome": strict_pos_recovered,
                "strict_hpa_recovery_rate": float(strict_pos_recovered / len(CLINICAL_POSITIVE_CONTROLS)),
                "n_validated_plasma_membrane": val_pm_pos,
                "n_predicted_membrane_only": pred_only_pos,
                "n_canonical_surface_antigen": int((pos_df["antigen_modality_class"] == "canonical_surface_antigen").sum()),
                "n_adc_primary_pass": int(pos_df["adc_primary_screen_pass"].sum()),
                "n_cart_primary_pass": int(pos_df["cart_primary_screen_pass"].sum()),
                "n_cart_tumor_intrinsic_pass": int(pos_df["cart_tumor_intrinsic_screen_pass"].sum()),
                "not_in_strict_hpa_surfaceome": not_hpa_pos,
            },
            "top_putative_tumor_intrinsic_candidates": top_ti,
            "top_caf_stroma_candidates": top_caf,
            "biological_caveats": [
                (
                    "Mesenchymal sarcoma caveat: Because sarcomas derive from mesenchymal/fibroblastic "
                    "lineages, even pure DepMap sarcoma cell lines retain endogenous expression of CAF-associated "
                    "markers (FAP, LRRC15, CD248, PDGFRB, ADAM12). Leave-one-out rho_caf >= 0.50 in TCGA-SARC "
                    "separates stroma/ECM-coexpressed targets (e.g., CD276 rho_caf=0.64 in adult soft-tissue "
                    "TCGA-SARC vs putative_tumor_intrinsic rho_caf=0.02 in pediatric TARGET-OS)."
                ),
                (
                    "Subcellular topology & modality caveat: HPA subcellular immunofluorescence annotates some "
                    "intracellular/nuclear/cytoskeletal proteins (e.g., CEP55 [Uncertain], SOX11 [Uncertain], "
                    "RAPSN, HMMR, PRAME) with 'Plasma membrane' or 'CD markers'. These are classified "
                    "`noncanonical_or_intracellular` with `adc_primary_screen_pass=False`, "
                    "`cart_primary_screen_pass=False`, `cart_tumor_intrinsic_screen_pass=False`, and "
                    "`extracellular_access_verified=False`. Note: PRAME retains an explicit literature epitope "
                    "caveat (PubMed 29029482; peptide-HLA / extracellular epitope report)."
                ),
            ],
        },
        "non_finite_csv_check": {
            "dependencies_csv_inf_count": int(
                np.isinf(part_a_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)).sum()
            ),
            "surfaceome_csv_inf_count": int(
                np.isinf(part_b_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)).sum()
            ),
        },
    }
    _write_strict_json(out_audit, audit)
    logger.info("Therapeutic window analysis complete: %s, %s, %s", out_part_a.name, out_part_b.name, out_audit.name)
    return audit


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from sarcoma_drug_discovery.config import load_config

    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "config.yaml")
    run_analyze_therapeutic_window(cfg, repo_root, fetch_missing_cbioportal=True)
