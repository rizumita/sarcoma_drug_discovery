"""Step 2: Cohort extraction, subtype grouping, deduplication, and PRISM aggregation."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256

logger = logging.getLogger(__name__)

_SALT_SUFFIXES = (
    "hydrochloride",
    "dihydrochloride",
    "hcl",
    "mesylate",
    "methanesulfonate",
    "maleate",
    "dimaleate",
    "disodium",
    "monosodium",
    "sodium",
    "potassium",
    "sulfate",
    "sulphate",
    "hemisulfate",
    "tartrate",
    "bitartrate",
    "citrate",
    "acetate",
    "diacetate",
    "phosphate",
    "besylate",
    "fumarate",
    "hemifumarate",
    "tosylate",
    "succinate",
    "oxalate",
    "hydrobromide",
    "hbr",
    "bromide",
    "chloride",
    "nitrate",
    "monohydrate",
    "dihydrate",
    "trihydrate",
    "hydrate",
    "hemihydrate",
    "sesquihydrate",
    "anhydrous",
    "lactate",
    "gluconate",
    "malate",
    "salicylate",
    "tosilate",
    "mesilate",
    "besilate",
    "esilate",
    "esylate",
    "olamine",
    "choline",
    "calcium",
    "magnesium",
    "zinc",
    "meglumine",
    "tromethamine",
    "dipropionate",
    "propionate",
    "valerate",
    "butyrate",
    "furoate",
    "acetonide",
    "pivalate",
)

_SALT_PATTERN = re.compile(
    r"(?:\s+|-)+(?:%s)(?:(?:\s+|-)+(?:%s))*\s*$"
    % ("|".join(_SALT_SUFFIXES), "|".join(_SALT_SUFFIXES)),
    flags=re.IGNORECASE,
)

_GENE_COL_PATTERN = re.compile(r"^\s*([^\s(]+)\s*(?:\((\d+)\))?\s*$")
_BROAD_CORE_PATTERN = re.compile(r"^(?:BRD:)?(BRD-[A-Za-z0-9]{9})(?:-|$)", flags=re.IGNORECASE)

_PHASE_PRIORITY_ORDER = {
    "withdrawn": 100,
    "launched": 50,
    "approved": 50,
    "phase 4": 50,
    "phase 3": 30,
    "phase 2": 20,
    "phase 1": 10,
    "preclinical": 5,
}


def slugify_subtype(name: str, max_len: int = 48) -> str:
    """Convert subtype name into a lowercase filesystem-safe slug, bounded to max_len."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    if not slug:
        return "unknown"
    if len(slug) <= max_len:
        return slug
    # Trim cleanly at an underscore word boundary when possible.
    cut = slug[:max_len].rstrip("_")
    if "_" in cut:
        boundary = cut.rsplit("_", 1)[0]
        if len(boundary) >= max_len // 2:
            cut = boundary
    return cut.strip("_") or slug[:max_len]


def extract_broad_core_id(broad_id: str | None) -> str:
    """Extract 13-char compound core ID 'BRD-XXXXXXXXX' from a full Broad sample ID."""
    if broad_id is None or (isinstance(broad_id, float) and np.isnan(broad_id)):
        return ""
    text = str(broad_id).strip()
    match = _BROAD_CORE_PATTERN.match(text)
    if match:
        return match.group(1).upper()
    return ""


def normalize_drug_name(name: str | None) -> str:
    """Lowercase, trim, and strip trailing common pharmaceutical salt suffixes."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    cleaned = " ".join(str(name).strip().lower().split())
    if not cleaned:
        return ""
    # Iteratively strip trailing salt words (e.g. "imatinib mesylate" -> "imatinib").
    while True:
        updated = _SALT_PATTERN.sub("", cleaned).strip()
        if not updated or updated == cleaned:
            break
        cleaned = updated
    return cleaned


def canonicalize_match_name(name: str | None) -> str:
    """Normalize drug name for cross-database matching (hyphens/underscores -> spaces)."""
    norm = normalize_drug_name(name)
    if not norm:
        return ""
    return " ".join(re.sub(r"[-_]+", " ", norm).split())


def parse_gene_column(col: str) -> tuple[str, str | None]:
    """Parse DepMap CRISPR column 'CDK4 (1019)' -> ('CDK4', '1019')."""
    text = str(col).strip()
    match = _GENE_COL_PATTERN.match(text)
    if match:
        symbol = match.group(1).strip().upper()
        entrez = match.group(2)
        return symbol, entrez
    return text.upper(), None


def load_common_essentials(path: Path) -> set[str]:
    """Load gene symbols from CRISPRInferredCommonEssentials.csv."""
    df = pd.read_csv(path)
    if df.empty:
        return set()
    col = df.columns[0]
    for candidate in ("gene", "Gene", "symbol", "Symbol"):
        if candidate in df.columns:
            col = candidate
            break
    symbols: set[str] = set()
    for val in df[col].dropna().astype(str):
        sym, _ = parse_gene_column(val)
        if sym:
            symbols.add(sym)
    return symbols


def _read_matrix_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, low_memory=False)
    df.index = df.index.astype(str).str.strip()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_and_orient_matrix(
    path: Path,
    model_ids: set[str],
    *,
    orientation: str = "auto",
    id_column: str = "ModelID",
) -> pd.DataFrame:
    """Load a numeric matrix CSV and orient it as rows=ModelID, cols=features."""
    raw = pd.read_csv(path, low_memory=False)
    if raw.empty:
        return pd.DataFrame()

    if id_column in raw.columns:
        idx_col = id_column
    else:
        idx_col = str(raw.columns[0])
    df = raw.set_index(idx_col)
    df.index = df.index.astype(str).str.strip()
    df.columns = [str(c).strip() for c in df.columns]

    should_transpose = False
    if orientation == "features_x_models":
        should_transpose = True
    elif orientation == "models_x_features":
        should_transpose = False
    else:
        row_matches = len(set(df.index) & model_ids)
        col_matches = len(set(df.columns) & model_ids)
        if col_matches > row_matches:
            should_transpose = True

    if should_transpose:
        df = df.transpose()
        df.index = df.index.astype(str).str.strip()
        df.columns = [str(c).strip() for c in df.columns]

    df = df.apply(pd.to_numeric, errors="coerce")
    df.index.name = "ModelID"
    return df


def _deduplicate_models(
    model_df: pd.DataFrame,
    modality_ids: set[str],
    matrix_missing_rate: pd.Series,
    *,
    deduplicate: bool,
) -> tuple[pd.DataFrame, int]:
    """Optionally select one representative cell line per PatientID (deterministic)."""
    sub = model_df[model_df["ModelID"].isin(modality_ids)].copy()
    if "PatientID" not in sub.columns:
        return sub, 0

    pid_series = sub["PatientID"].dropna().astype(str).str.strip()
    pid_series = pid_series[pid_series != ""]
    dup_count = int(pid_series.duplicated(keep="first").sum())
    if not deduplicate or dup_count == 0:
        return sub, dup_count

    sub["_pid_norm"] = sub["PatientID"].fillna("").astype(str).str.strip()
    sub["_missing_rate"] = sub["ModelID"].map(matrix_missing_rate).fillna(1.0)
    with_pid = sub[sub["_pid_norm"] != ""].sort_values(
        by=["_pid_norm", "_missing_rate", "ModelID"],
        ascending=[True, True, True],
    )
    kept_with_pid = with_pid.drop_duplicates(subset=["_pid_norm"], keep="first")
    without_pid = sub[sub["_pid_norm"] == ""]
    result = pd.concat([kept_with_pid, without_pid], ignore_index=True)
    result = result.drop(columns=["_pid_norm", "_missing_rate"]).sort_values("ModelID")
    return result, dup_count


def _build_subtype_groups(
    sarcoma_df: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, dict[str, object]]:
    """Build non-overlapping subtype groups plus pan_sarcoma."""
    split_set = {s.strip().lower() for s in config.cohort.subtype_split_diseases}
    groups: dict[str, dict[str, object]] = {
        "pan_sarcoma": {
            "label": "Pan-Sarcoma (All Soft Tissue & Bone)",
            "model_ids": sorted(sarcoma_df["ModelID"].tolist()),
        }
    }

    labels: list[str] = []
    for _, row in sarcoma_df.iterrows():
        primary = str(row.get("OncotreePrimaryDisease", "") or "").strip()
        subtype = str(row.get("OncotreeSubtype", "") or "").strip()
        if primary.lower() in split_set and subtype and subtype.lower() not in {"nan", "none"}:
            labels.append(subtype)
        elif primary and primary.lower() not in {"nan", "none"}:
            labels.append(primary)
        elif subtype and subtype.lower() not in {"nan", "none"}:
            labels.append(subtype)
        else:
            labels.append("Unknown Sarcoma")

    temp = sarcoma_df.copy()
    temp["_group_label"] = labels
    for label, grp in temp.groupby("_group_label", sort=True):
        slug = slugify_subtype(label)
        if slug == "pan_sarcoma":
            slug = "pan_sarcoma_group"
        # Guarantee uniqueness if two raw labels collide after slugification.
        unique_slug = slug
        suffix = 2
        while unique_slug in groups:
            unique_slug = f"{slug}_{suffix}"
            suffix += 1
        groups[unique_slug] = {
            "label": str(label),
            "model_ids": sorted(grp["ModelID"].tolist()),
        }
    return groups


def build_modality_cohort(
    model_df: pd.DataFrame,
    matrix: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, object]:
    """Extract sarcoma/subtype & non-sarcoma solid tumor control cohorts for one modality.

    Shared by preprocess (`build_cohorts`) and Phase 3A external validation so NaN handling,
    exclusion filters, patient deduplication order (lowest missing rate first), and subtype
    slugification remain identical across datasets.
    """
    df = model_df.copy()
    df["ModelID"] = df["ModelID"].astype(str).str.strip()
    for col in ("OncotreeLineage", "OncotreePrimaryDisease", "OncotreeSubtype"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        else:
            df[col] = ""

    exclude_diseases = {d.strip().lower() for d in config.cohort.exclude_primary_diseases}
    exclude_model_types = {m.strip().lower() for m in config.cohort.exclude_model_types}
    sarcoma_lineages = {l.strip().lower() for l in config.cohort.sarcoma_lineages}
    control_exclude_lineages = {l.strip().lower() for l in config.cohort.control_exclude_lineages}

    primary_lower = df["OncotreePrimaryDisease"].str.lower()
    is_excluded_disease = primary_lower.isin(exclude_diseases)
    if exclude_model_types and "DepmapModelType" in df.columns:
        is_excluded_type = (
            df["DepmapModelType"].fillna("").astype(str).str.strip().str.lower().isin(exclude_model_types)
        )
    else:
        is_excluded_type = pd.Series(False, index=df.index)

    excluded_non_cancer_count = int((is_excluded_disease | is_excluded_type).sum())
    eligible = df[~(is_excluded_disease | is_excluded_type)].copy()
    eligible_lineage = eligible["OncotreeLineage"].str.lower()

    sarcoma_all = eligible[eligible_lineage.isin(sarcoma_lineages)].copy()
    control_all = eligible[
        (eligible_lineage != "") & (~eligible_lineage.isin(control_exclude_lineages))
    ].copy()

    mod_ids = set(matrix.index.astype(str))
    missing_rate = matrix.isna().mean(axis=1) if not matrix.empty else pd.Series(dtype=float)

    sarc_mod, sarc_dup = _deduplicate_models(
        sarcoma_all, mod_ids, missing_rate, deduplicate=config.cohort.deduplicate_by_patient
    )
    ctrl_mod, ctrl_dup = _deduplicate_models(
        control_all, mod_ids, missing_rate, deduplicate=config.cohort.deduplicate_by_patient
    )

    groups = _build_subtype_groups(sarc_mod, config)
    valid_subtypes: dict[str, dict[str, object]] = {}
    dropped_subtypes: dict[str, dict[str, object]] = {}
    all_subtypes: dict[str, dict[str, object]] = {}
    for slug, info in groups.items():
        ids = info["model_ids"]
        n_ids = len(ids)
        entry = {
            "label": info["label"],
            "model_ids": ids,
            "n_sarcoma": n_ids,
        }
        all_subtypes[slug] = entry
        if n_ids >= config.cohort.min_samples_sarcoma:
            valid_subtypes[slug] = entry
        else:
            dropped_subtypes[slug] = entry

    return {
        "control_ids": sorted(ctrl_mod["ModelID"].tolist()),
        "n_control": int(len(ctrl_mod)),
        "n_sarcoma_total": int(len(sarc_mod)),
        "patient_duplicates_sarcoma": sarc_dup,
        "patient_duplicates_control": ctrl_dup,
        "subtypes": valid_subtypes,
        "dropped_subtypes": dropped_subtypes,
        "all_subtypes": all_subtypes,
        "excluded_non_cancer_or_type": excluded_non_cancer_count,
    }


def build_cohorts(
    model_df: pd.DataFrame,
    crispr_matrix: pd.DataFrame,
    prism_matrix: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, object]:
    """Extract sarcoma & non-sarcoma solid tumor control cohorts per modality."""
    crispr_full = build_modality_cohort(model_df, crispr_matrix, config)
    prism_full = build_modality_cohort(model_df, prism_matrix, config)
    keep_keys = (
        "control_ids",
        "n_control",
        "n_sarcoma_total",
        "patient_duplicates_sarcoma",
        "patient_duplicates_control",
        "subtypes",
        "dropped_subtypes",
    )
    return {
        "excluded_non_cancer_or_type": int(crispr_full["excluded_non_cancer_or_type"]),
        "deduplicate_by_patient": config.cohort.deduplicate_by_patient,
        "crispr": {k: crispr_full[k] for k in keep_keys},
        "prism": {k: prism_full[k] for k in keep_keys},
    }


def _merge_phase_values(values: pd.Series) -> str:
    """Merge clinical_phase strings across duplicate batches, never dropping Withdrawn."""
    non_empty = [str(v).strip() for v in values.dropna() if str(v).strip()]
    if not non_empty:
        return ""
    for val in non_empty:
        if "withdrawn" in val.lower():
            return val
    # Otherwise pick the highest recognized development phase.
    best_val = non_empty[0]
    best_score = -1
    for val in non_empty:
        low = val.lower()
        score = 0
        for key, prio in _PHASE_PRIORITY_ORDER.items():
            if key in low:
                score = max(score, prio)
        if score > best_score:
            best_score = score
            best_val = val
    return best_val


def _first_non_empty(values: pd.Series) -> str:
    for v in values.dropna():
        s = str(v).strip()
        if s and s.lower() != "nan":
            return s
    return ""


def _merge_delimited_unique(values: pd.Series) -> str:
    seen: list[str] = []
    seen_low: set[str] = set()
    for v in values.dropna():
        text = str(v).strip()
        if not text or text.lower() == "nan":
            continue
        for token in re.split(r"[,;|]", text):
            tok = token.strip()
            if tok and tok.lower() not in seen_low:
                seen_low.add(tok.lower())
                seen.append(tok)
    return ", ".join(seen)


def _normalize_prism_meta_columns(prism_meta: pd.DataFrame) -> pd.DataFrame:
    """Normalize PRISM 24Q2 / legacy metadata column aliases to canonical schema."""
    meta = prism_meta.copy()
    meta.columns = [str(c).strip() for c in meta.columns]
    col_lookup = {c.lower(): c for c in meta.columns}

    def _pick(aliases: tuple[str, ...]) -> pd.Series | None:
        for alias in aliases:
            actual = col_lookup.get(alias.lower())
            if actual is not None:
                return meta[actual]
        return None

    out = meta.copy()

    # column_name: prefer explicit column_name, fallback to PRISM 24Q2 IDs.
    if "column_name" not in out.columns:
        ids_s = _pick(("IDs",))
        if ids_s is not None:
            out["column_name"] = ids_s.fillna("").astype(str).str.strip()

    # broad_id: prefer explicit broad_id, fallback to IDs stripped of leading 'BRD:'.
    if "broad_id" not in out.columns:
        ids_s = _pick(("IDs",))
        if ids_s is not None:
            out["broad_id"] = (
                ids_s.fillna("")
                .astype(str)
                .str.strip()
                .str.replace(r"^BRD:", "", regex=True)
            )
        else:
            out["broad_id"] = ""

    # name, moa, target aliases.
    if "name" not in out.columns:
        s = _pick(("Drug.Name", "pert_iname"))
        out["name"] = s if s is not None else ""
    if "moa" not in out.columns:
        s = _pick(("MOA",))
        out["moa"] = s if s is not None else ""
    if "target" not in out.columns:
        s = _pick(("repurposing_target",))
        out["target"] = s if s is not None else ""
    if "indication" not in out.columns:
        s = _pick(("indication", "disease_area"))
        if s is not None:
            out["indication"] = s

    return out


def aggregate_prism_compounds(
    prism_matrix: pd.DataFrame,
    prism_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Aggregate duplicate PRISM batches/doses per compound using column-wise median.

    Uses exact ID/name matching only (no substring matching).
    """
    meta = _normalize_prism_meta_columns(prism_meta)
    meta["broad_id"] = meta["broad_id"].fillna("").astype(str).str.strip()
    meta["name"] = meta["name"].fillna("").astype(str).str.strip()
    if "column_name" in meta.columns:
        meta["column_name"] = meta["column_name"].fillna("").astype(str).str.strip()

    feature_cols = [str(c).strip() for c in prism_matrix.columns]
    n_features_before = len(feature_cols)

    # Build exact-match lookup tables from metadata (no partial/substring matching).
    col_to_meta_idx: dict[str, int] = {}
    if "column_name" in meta.columns:
        for idx, val in meta["column_name"].items():
            if val and val not in col_to_meta_idx:
                col_to_meta_idx[val] = int(idx)

    broad_to_meta_idx: dict[str, int] = {}
    for idx, val in meta["broad_id"].items():
        if val and val not in broad_to_meta_idx:
            broad_to_meta_idx[val] = int(idx)

    name_norm_to_meta_idx: dict[str, int] = {}
    for idx, val in meta["name"].items():
        norm = normalize_drug_name(val)
        if norm and norm not in name_norm_to_meta_idx:
            name_norm_to_meta_idx[norm] = int(idx)

    # Map each matrix feature column to a canonical grouping key so that
    # batch/salt variants (different full broad_ids) collapse into 1 compound entry.
    feature_mapping: dict[str, tuple[str, int | None]] = {}
    unmatched_count = 0
    for col in feature_cols:
        meta_idx: int | None = None
        if col in col_to_meta_idx:
            meta_idx = col_to_meta_idx[col]
        elif col in broad_to_meta_idx:
            meta_idx = broad_to_meta_idx[col]
        else:
            norm_col = normalize_drug_name(col)
            if norm_col in name_norm_to_meta_idx:
                meta_idx = name_norm_to_meta_idx[norm_col]

        if meta_idx is not None:
            row = meta.loc[meta_idx]
            broad_id = str(row.get("broad_id", "") or "").strip()
            drug_name = str(row.get("name", "") or "").strip()
            norm_name = normalize_drug_name(drug_name)
            core_id = extract_broad_core_id(broad_id)
            if norm_name:
                group_key = f"name:{norm_name}"
            elif core_id:
                group_key = f"core:{core_id}"
            elif broad_id:
                group_key = f"brd:{broad_id}"
            else:
                group_key = f"col:{col}"
        else:
            group_key = f"col:{col}"
            unmatched_count += 1
        feature_mapping[col] = (group_key, meta_idx)

    # Group matrix columns by canonical group_key and take per-cell-line median.
    group_to_cols: dict[str, list[str]] = {}
    group_to_meta_rows: dict[str, list[int]] = {}
    for col in feature_cols:
        gkey, meta_idx = feature_mapping[col]
        group_to_cols.setdefault(gkey, []).append(col)
        if meta_idx is not None:
            group_to_meta_rows.setdefault(gkey, []).append(meta_idx)

    agg_series: dict[str, pd.Series] = {}
    meta_records: list[dict[str, object]] = []
    used_compound_keys: set[str] = set()

    optional_cols = ["clinical_phase", "indication", "inchikey", "smiles", "pubchem_cid", "route"]
    # Support case-insensitive column aliases commonly seen in DepMap/PRISM releases.
    col_lookup = {c.lower(): c for c in meta.columns}

    def _get_col(row_indices: list[int], canonical: str) -> pd.Series:
        actual = col_lookup.get(canonical.lower())
        if actual is None:
            return pd.Series([], dtype=object)
        return meta.loc[row_indices, actual]

    for gkey in sorted(group_to_cols.keys()):
        cols = group_to_cols[gkey]
        m_indices = sorted(set(group_to_meta_rows.get(gkey, [])))

        if m_indices:
            broad_ids = sorted(
                {
                    str(b).strip()
                    for b in meta.loc[m_indices, "broad_id"].dropna().astype(str)
                    if str(b).strip()
                }
            )
            broad_id = broad_ids[0] if broad_ids else ""
            drug_name = _first_non_empty(meta.loc[m_indices, "name"]) or broad_id or gkey
            moa = _merge_delimited_unique(meta.loc[m_indices, "moa"])
            target = _merge_delimited_unique(meta.loc[m_indices, "target"])
            phase = _merge_phase_values(_get_col(m_indices, "clinical_phase"))
            indication = _merge_delimited_unique(_get_col(m_indices, "indication"))
            inchikey = _first_non_empty(_get_col(m_indices, "inchikey"))
            smiles = _first_non_empty(_get_col(m_indices, "smiles"))
            pubchem_cid = _first_non_empty(_get_col(m_indices, "pubchem_cid"))
            route = _first_non_empty(_get_col(m_indices, "route"))
            synonyms = _merge_delimited_unique(_get_col(m_indices, "synonyms"))
        else:
            raw_col = gkey.split(":", 1)[1] if ":" in gkey else gkey
            drug_name = raw_col
            broad_id = ""
            moa = ""
            target = ""
            phase = ""
            indication = ""
            inchikey = ""
            smiles = ""
            pubchem_cid = ""
            route = ""
            synonyms = ""

        # Representative compound_key: lexicographically smallest broad_id if present, else fallback.
        if broad_id:
            compound_key = broad_id
        else:
            compound_key = gkey.split(":", 1)[1] if ":" in gkey else gkey
        if compound_key in used_compound_keys:
            suffix = 2
            while f"{compound_key}_{suffix}" in used_compound_keys:
                suffix += 1
            compound_key = f"{compound_key}_{suffix}"
        used_compound_keys.add(compound_key)

        if len(cols) == 1:
            agg_series[compound_key] = prism_matrix[cols[0]]
        else:
            agg_series[compound_key] = prism_matrix[cols].median(axis=1, skipna=True)

        record: dict[str, object] = {
            "compound_key": compound_key,
            "broad_id": broad_id,
            "drug_name": drug_name,
            "drug_name_norm": normalize_drug_name(drug_name),
            "moa": moa,
            "target": target,
            "clinical_phase_raw": phase,
            "indication": indication,
            "inchikey": inchikey,
            "smiles": smiles,
            "pubchem_cid": pubchem_cid,
            "route": route,
            "synonyms": synonyms,
            "n_aggregated_entries": len(cols),
        }
        # Keep mypy/readers aware of optional_cols contract.
        _ = optional_cols
        meta_records.append(record)

    agg_matrix = pd.DataFrame(agg_series, index=prism_matrix.index)
    agg_matrix.index.name = "ModelID"
    agg_meta = pd.DataFrame(meta_records)

    stats = {
        "n_prism_features_before": n_features_before,
        "n_prism_compounds_after": len(agg_series),
        "n_prism_unmatched_features": unmatched_count,
        "n_prism_duplicates_collapsed": n_features_before - len(agg_series),
    }
    return agg_matrix, agg_meta, stats


def _clean_text(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    text = str(val).strip()
    return "" if text.lower() in {"nan", "none"} else text


def enrich_prism_meta_with_repurposing_hub(
    agg_meta: pd.DataFrame,
    hub_drugs_df: pd.DataFrame | None = None,
    hub_samples_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Backfill missing PRISM metadata fields from Broad Drug Repurposing Hub tables.

    Never overwrites existing non-empty values. Exact ID/normalized-name matching only.
    """
    out = agg_meta.copy()
    for col in ("clinical_phase_raw", "indication", "moa", "target", "inchikey", "smiles", "pubchem_cid"):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].map(_clean_text)

    samples_by_broad: dict[str, dict[str, str]] = {}
    samples_by_core: dict[str, dict[str, str]] = {}
    samples_by_name: dict[str, dict[str, str]] = {}
    if hub_samples_df is not None and not hub_samples_df.empty:
        s_df = hub_samples_df.copy()
        s_df.columns = [str(c).strip().lower() for c in s_df.columns]
        for _, row in s_df.iterrows():
            bid = _clean_text(row.get("broad_id")).replace("BRD:", "", 1)
            core = extract_broad_core_id(bid)
            iname = _clean_text(row.get("pert_iname"))
            rec = {
                "pert_iname": iname,
                "inchikey": _clean_text(row.get("inchikey")),
                "smiles": _clean_text(row.get("smiles")),
                "pubchem_cid": _clean_text(row.get("pubchem_cid")),
            }
            if bid and bid not in samples_by_broad:
                samples_by_broad[bid] = rec
            if core and core not in samples_by_core:
                samples_by_core[core] = rec
            norm = normalize_drug_name(iname)
            if norm and norm not in samples_by_name:
                samples_by_name[norm] = rec

    drugs_by_name: dict[str, dict[str, str]] = {}
    if hub_drugs_df is not None and not hub_drugs_df.empty:
        d_df = hub_drugs_df.copy()
        d_df.columns = [str(c).strip().lower() for c in d_df.columns]
        for _, row in d_df.iterrows():
            iname = _clean_text(row.get("pert_iname"))
            norm = normalize_drug_name(iname)
            if not norm or norm in drugs_by_name:
                continue
            ind = _clean_text(row.get("indication"))
            area = _clean_text(row.get("disease_area"))
            drugs_by_name[norm] = {
                "clinical_phase": _clean_text(row.get("clinical_phase")),
                "indication": ind if ind else area,
                "moa": _clean_text(row.get("moa")),
                "target": _clean_text(row.get("target")),
            }

    n_sample_hits = 0
    n_drug_hits = 0
    n_phase_filled = 0
    n_inchikey_filled = 0

    for idx in out.index:
        bid = _clean_text(out.at[idx, "broad_id"])
        if bid.startswith("BRD:"):
            bid = bid[4:]
        name_norm = _clean_text(out.at[idx, "drug_name_norm"]) or normalize_drug_name(
            _clean_text(out.at[idx, "drug_name"])
        )

        # 1. Sample table lookup (exact broad_id -> 13-char core ID -> normalized name)
        core = extract_broad_core_id(bid)
        sample_hit = samples_by_broad.get(bid) if bid else None
        if sample_hit is None and core:
            sample_hit = samples_by_core.get(core)
        if sample_hit is None and name_norm:
            sample_hit = samples_by_name.get(name_norm)
        sample_name_norm = ""
        if sample_hit is not None:
            n_sample_hits += 1
            sample_name_norm = normalize_drug_name(sample_hit["pert_iname"])
            if not out.at[idx, "inchikey"] and sample_hit["inchikey"]:
                out.at[idx, "inchikey"] = sample_hit["inchikey"]
                n_inchikey_filled += 1
            if not out.at[idx, "smiles"] and sample_hit["smiles"]:
                out.at[idx, "smiles"] = sample_hit["smiles"]
            if not out.at[idx, "pubchem_cid"] and sample_hit["pubchem_cid"]:
                out.at[idx, "pubchem_cid"] = sample_hit["pubchem_cid"]

        # 2. Drug table lookup (drug_name_norm -> sample pert_iname_norm)
        drug_hit = drugs_by_name.get(name_norm) if name_norm else None
        if drug_hit is None and sample_name_norm:
            drug_hit = drugs_by_name.get(sample_name_norm)
        if drug_hit is not None:
            n_drug_hits += 1
            if not out.at[idx, "clinical_phase_raw"] and drug_hit["clinical_phase"]:
                out.at[idx, "clinical_phase_raw"] = drug_hit["clinical_phase"]
                n_phase_filled += 1
            if not out.at[idx, "indication"] and drug_hit["indication"]:
                out.at[idx, "indication"] = drug_hit["indication"]
            if not out.at[idx, "moa"] and drug_hit["moa"]:
                out.at[idx, "moa"] = drug_hit["moa"]
            if not out.at[idx, "target"] and drug_hit["target"]:
                out.at[idx, "target"] = drug_hit["target"]

    stats = {
        "n_hub_sample_hits": n_sample_hits,
        "n_hub_drug_hits": n_drug_hits,
        "n_hub_phase_filled": n_phase_filled,
        "n_hub_inchikey_filled": n_inchikey_filled,
    }
    return out, stats


def run_preprocess(config: PipelineConfig, base_dir: Path) -> dict[str, object]:
    """Run Step 2 preprocessing and write processed artifacts to data/processed/."""
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    model_path = raw_dir / str(config.data.files.model.filename)
    crispr_path = raw_dir / str(config.data.files.crispr_effect.filename)
    essentials_path = raw_dir / str(config.data.files.common_essentials.filename)
    prism_matrix_path = raw_dir / str(config.data.files.prism_matrix.filename)
    prism_meta_path = raw_dir / str(config.data.files.prism_meta.filename)

    model_df = pd.read_csv(model_path, low_memory=False)
    model_df["ModelID"] = model_df["ModelID"].astype(str).str.strip()
    model_ids = set(model_df["ModelID"])

    crispr_matrix = load_and_orient_matrix(
        crispr_path,
        model_ids,
        orientation=config.data.files.crispr_effect.matrix_orientation,
        id_column=config.data.files.crispr_effect.id_column,
    )
    prism_matrix_raw = load_and_orient_matrix(
        prism_matrix_path,
        model_ids,
        orientation=config.data.files.prism_matrix.matrix_orientation,
        id_column=config.data.files.prism_matrix.id_column,
    )
    prism_meta_raw = pd.read_csv(prism_meta_path, low_memory=False)
    common_essentials = sorted(load_common_essentials(essentials_path))

    cohorts = build_cohorts(model_df, crispr_matrix, prism_matrix_raw, config)
    prism_agg_matrix, prism_agg_meta, prism_agg_stats = aggregate_prism_compounds(
        prism_matrix_raw, prism_meta_raw
    )

    # Optionally backfill PRISM 24Q2 metadata using Broad Drug Repurposing Hub tables.
    hub_drugs_df: pd.DataFrame | None = None
    hub_samples_df: pd.DataFrame | None = None
    hub_hashes: dict[str, str] = {}
    if config.data.files.repurposing_hub_drugs.filename:
        hd_path = raw_dir / config.data.files.repurposing_hub_drugs.filename
        if hd_path.exists():
            hub_drugs_df = pd.read_csv(hd_path, sep="\t", comment="!", low_memory=False)
            hub_hashes["repurposing_hub_drugs"] = compute_sha256(hd_path)
    if config.data.files.repurposing_hub_samples.filename:
        hs_path = raw_dir / config.data.files.repurposing_hub_samples.filename
        if hs_path.exists():
            hub_samples_df = pd.read_csv(hs_path, sep="\t", comment="!", low_memory=False)
            hub_hashes["repurposing_hub_samples"] = compute_sha256(hs_path)

    hub_stats = {
        "n_hub_sample_hits": 0,
        "n_hub_drug_hits": 0,
        "n_hub_phase_filled": 0,
        "n_hub_inchikey_filled": 0,
    }
    if hub_drugs_df is not None or hub_samples_df is not None:
        prism_agg_meta, hub_stats = enrich_prism_meta_with_repurposing_hub(
            prism_agg_meta,
            hub_drugs_df=hub_drugs_df,
            hub_samples_df=hub_samples_df,
        )
        logger.info(
            "Repurposing Hub backfill: sample_hits=%d, drug_hits=%d, phase_filled=%d, inchikey_filled=%d",
            hub_stats["n_hub_sample_hits"],
            hub_stats["n_hub_drug_hits"],
            hub_stats["n_hub_phase_filled"],
            hub_stats["n_hub_inchikey_filled"],
        )

    # Save processed artifacts as CSV/JSON (no extra binary dependencies).
    crispr_matrix.to_csv(proc_dir / "crispr_matrix.csv")
    prism_agg_matrix.to_csv(proc_dir / "prism_matrix.csv")
    prism_agg_meta.to_csv(proc_dir / "prism_meta.csv", index=False)

    input_hashes: dict[str, str] = {}
    for key, p in [
        ("model", model_path),
        ("crispr_effect", crispr_path),
        ("common_essentials", essentials_path),
        ("prism_matrix", prism_matrix_path),
        ("prism_meta", prism_meta_path),
    ]:
        input_hashes[key] = compute_sha256(p)
    input_hashes.update(hub_hashes)

    summary = {
        "cohorts": cohorts,
        "common_essentials_count": len(common_essentials),
        "common_essentials": common_essentials,
        "prism_aggregation": prism_agg_stats,
        "repurposing_hub_backfill": hub_stats,
        "input_hashes": input_hashes,
    }
    (proc_dir / "preprocess_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "Preprocess complete: CRISPR %d subtypes, PRISM %d subtypes, PRISM %d -> %d compounds.",
        len(cohorts["crispr"]["subtypes"]),
        len(cohorts["prism"]["subtypes"]),
        prism_agg_stats["n_prism_features_before"],
        prism_agg_stats["n_prism_compounds_after"],
    )
    return summary
