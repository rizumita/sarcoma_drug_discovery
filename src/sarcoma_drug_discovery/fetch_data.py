"""Step 1: Download and validate DepMap/PRISM raw input files."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
import tarfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import requests

from sarcoma_drug_discovery.config import FileSpec, PipelineConfig

logger = logging.getLogger(__name__)

DEPMAP_PORTAL_URL = "https://depmap.org/portal/data_page/?tab=allData"


class DataFetchError(RuntimeError):
    """Raised when required raw data files cannot be fetched or validated."""


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_cbioportal_study_tarball(
    study_api_url: str,
    dest: Path,
    gene_symbols: Sequence[str],
    *,
    expected_sha256: str | None = None,
    timeout: float = 60.0,
) -> Path:
    """Fetch a cBioPortal study via REST API and package a standard `.tar.gz` bundle."""
    cleaned = study_api_url.rstrip("/")
    marker = "/studies/"
    if marker not in cleaned:
        raise DataFetchError(f"Invalid cBioPortal study API URL: {study_api_url}")
    api_base, study_id = cleaned.split(marker, 1)
    study_id = study_id.split("/")[0].strip()
    if not study_id:
        raise DataFetchError(f"Could not parse study_id from URL: {study_api_url}")

    # 1. Patient clinical table
    r_pat = requests.get(
        f"{api_base}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "PATIENT", "pageSize": 100000},
        timeout=timeout,
    )
    r_pat.raise_for_status()
    pat_rows = r_pat.json()
    pat_df = pd.DataFrame(pat_rows)
    if pat_df.empty:
        raise DataFetchError(f"Empty patient clinical response for study {study_id}")
    pat_piv = (
        pat_df.pivot_table(
            index="patientId",
            columns="clinicalAttributeId",
            values="value",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={"patientId": "PATIENT_ID"})
    )
    pat_attr_cols = sorted(c for c in pat_piv.columns if c != "PATIENT_ID")
    pat_piv = pat_piv[["PATIENT_ID"] + pat_attr_cols].sort_values("PATIENT_ID")

    # 2. Sample clinical table
    r_smp = requests.get(
        f"{api_base}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "SAMPLE", "pageSize": 100000},
        timeout=timeout,
    )
    r_smp.raise_for_status()
    smp_rows = r_smp.json()
    smp_df = pd.DataFrame(smp_rows)
    if smp_df.empty:
        raise DataFetchError(f"Empty sample clinical response for study {study_id}")
    smp_piv = (
        smp_df.pivot_table(
            index=["patientId", "sampleId"],
            columns="clinicalAttributeId",
            values="value",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={"patientId": "PATIENT_ID", "sampleId": "SAMPLE_ID"})
    )
    smp_attr_cols = sorted(c for c in smp_piv.columns if c not in {"PATIENT_ID", "SAMPLE_ID"})
    smp_piv = smp_piv[["PATIENT_ID", "SAMPLE_ID"] + smp_attr_cols].sort_values(["PATIENT_ID", "SAMPLE_ID"])
    sample_ids = sorted(smp_piv["SAMPLE_ID"].astype(str).unique().tolist())

    # 3. Resolve HUGO gene symbols -> Entrez IDs
    uniq_genes = sorted({str(g).strip().upper() for g in gene_symbols if str(g).strip()})
    r_genes = requests.post(
        f"{api_base}/genes/fetch",
        params={"geneIdType": "HUGO_GENE_SYMBOL"},
        json=uniq_genes,
        timeout=timeout,
    )
    r_genes.raise_for_status()
    gene_objs = r_genes.json()
    entrez_to_hugo: dict[int, str] = {}
    for obj in gene_objs:
        eid = obj.get("entrezGeneId")
        sym = str(obj.get("hugoGeneSymbol", "")).strip().upper()
        if eid is not None and sym:
            entrez_to_hugo[int(eid)] = sym
    unresolved = sorted(set(uniq_genes) - set(entrez_to_hugo.values()))
    if unresolved:
        logger.warning("cBioPortal unresolved gene symbols (%d): %s", len(unresolved), unresolved)
    if not entrez_to_hugo:
        raise DataFetchError(f"No gene symbols resolved via cBioPortal API for {study_id}")

    # 4. Auto-discover best mRNA expression profile and fetch matrix
    preferred_profiles = [
        f"{study_id}_rna_seq_v2_mrna",
        f"{study_id}_mrna_seq_tpm",
        f"{study_id}_mrna_seq_fpkm",
        f"{study_id}_rna_seq_mrna",
    ]
    r_profiles = requests.get(
        f"{api_base}/studies/{study_id}/molecular-profiles",
        timeout=timeout,
    )
    r_profiles.raise_for_status()
    profiles_payload = r_profiles.json()
    available_profiles = {
        str(p.get("molecularProfileId", "")).strip()
        for p in (profiles_payload if isinstance(profiles_payload, list) else [])
        if isinstance(p, dict) and p.get("molecularProfileId")
    }
    if available_profiles:
        profile_id = next(
            (cand for cand in preferred_profiles if cand in available_profiles),
            None,
        )
        if profile_id is None:
            raise DataFetchError(
                f"No supported mRNA expression profile found for study {study_id}. "
                f"Checked {preferred_profiles}; available={sorted(available_profiles)}"
            )
    else:
        profile_id = preferred_profiles[0]
        logger.warning(
            "cBioPortal molecular-profiles lookup returned no molecularProfileId entries "
            "for '%s'; defaulting to '%s'",
            study_id,
            profile_id,
        )
    logger.info("Selected cBioPortal mRNA profile '%s' for study '%s'", profile_id, study_id)
    r_mol = requests.post(
        f"{api_base}/molecular-profiles/{profile_id}/molecular-data/fetch",
        json={"entrezGeneIds": sorted(entrez_to_hugo.keys()), "sampleIds": sample_ids},
        timeout=timeout,
    )
    r_mol.raise_for_status()
    mol_rows = r_mol.json()
    mol_df = pd.DataFrame(mol_rows)
    if mol_df.empty:
        raise DataFetchError(f"Empty expression response from {profile_id}")
    mol_df["Hugo_Symbol"] = mol_df["entrezGeneId"].astype(int).map(entrez_to_hugo)
    expr_piv = mol_df.pivot_table(
        index=["Hugo_Symbol", "entrezGeneId"],
        columns="sampleId",
        values="value",
        aggfunc="median",
    ).reset_index()
    expr_piv = expr_piv.rename(columns={"entrezGeneId": "Entrez_Gene_Id"})
    ordered_samples = sorted(c for c in expr_piv.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id"})
    expr_piv = expr_piv[["Hugo_Symbol", "Entrez_Gene_Id"] + ordered_samples].sort_values("Hugo_Symbol")

    meta_fetch = {
        "study_id": study_id,
        "api_url": study_api_url,
        "molecular_profile_id": profile_id,
        "n_patients": int(len(pat_piv)),
        "n_samples": int(len(smp_piv)),
        "n_genes_requested": int(len(uniq_genes)),
        "n_genes_resolved": int(len(entrez_to_hugo)),
        "unresolved_genes": unresolved,
        "n_expression_rows": int(len(expr_piv)),
    }

    # 5. Atomically write byte-deterministic .tar.gz archive (no wall-clock timestamps).
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    files_to_pack: list[tuple[str, bytes]] = [
        (f"{study_id}/data_clinical_patient.txt", pat_piv.to_csv(sep="\t", index=False).encode("utf-8")),
        (f"{study_id}/data_clinical_sample.txt", smp_piv.to_csv(sep="\t", index=False).encode("utf-8")),
        (f"{study_id}/data_mrna_seq_v2_rsem.txt", expr_piv.to_csv(sep="\t", index=False).encode("utf-8")),
        (f"{study_id}/meta_fetch.json", (json.dumps(meta_fetch, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")),
    ]
    try:
        with part_path.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
                with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                    for arcname, payload in files_to_pack:
                        info = tarfile.TarInfo(name=arcname)
                        info.size = len(payload)
                        info.mtime = 0
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.mode = 0o644
                        tf.addfile(info, io.BytesIO(payload))
        if expected_sha256:
            actual = compute_sha256(part_path)
            if actual.lower() != expected_sha256.lower():
                raise DataFetchError(
                    f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
                )
        os.replace(part_path, dest)
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise
    return dest


def download_file_atomic(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    timeout: float = 300.0,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Stream-download URL to a .part file, verify, and atomically move into place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            bytes_written = 0
            with part_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        fh.write(chunk)
                        bytes_written += len(chunk)
        if bytes_written == 0:
            raise DataFetchError(f"Downloaded file is empty: {url}")
        if expected_sha256:
            actual = compute_sha256(part_path)
            if actual.lower() != expected_sha256.lower():
                raise DataFetchError(
                    f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
                )
        os.replace(part_path, dest)
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise
    return dest


def validate_csv_file(
    path: Path,
    spec: FileSpec,
    *,
    is_matrix: bool = False,
) -> list[str]:
    """Validate file existence, non-empty size, checksum, required columns, and orientation."""
    if not path.exists():
        raise DataFetchError(f"Missing required file: {path}")
    if path.stat().st_size == 0:
        raise DataFetchError(f"File is empty: {path}")
    if spec.sha256:
        actual = compute_sha256(path)
        if actual.lower() != spec.sha256.lower():
            raise DataFetchError(
                f"SHA-256 mismatch for {path.name}: expected {spec.sha256}, got {actual}"
            )

    if path.suffix.lower() in {".rds", ".xlsx", ".xls", ".gz", ".tgz", ".tar", ".zip"}:
        return []
    if path.suffix.lower() in {".txt", ".tsv"}:
        header_df = pd.read_csv(path, sep="\t", comment="!", nrows=5)
    else:
        header_df = pd.read_csv(path, nrows=5)
    columns = [str(c) for c in header_df.columns]
    if len(columns) < 1:
        raise DataFetchError(f"CSV has no columns: {path}")

    if spec.required_columns:
        missing = [c for c in spec.required_columns if c not in columns]
        if missing:
            raise DataFetchError(
                f"File {path.name} is missing required columns {missing}. "
                f"Found columns (first 15): {columns[:15]}"
            )

    if is_matrix:
        if len(columns) < 2:
            raise DataFetchError(
                f"Matrix file {path.name} must contain an ID column and at least one feature/model."
            )
        first_col = columns[0]
        if spec.matrix_orientation == "models_x_features":
            if first_col not in {spec.id_column, "Unnamed: 0", "ModelID", "depmap_id"}:
                logger.warning(
                    "Matrix %s first column is %r (configured id_column=%r).",
                    path.name,
                    first_col,
                    spec.id_column,
                )
    return columns


def _manual_placement_message(
    key: str,
    spec: FileSpec,
    dest: Path,
    depmap_release: str,
    prism_release: str,
    reason: str,
) -> str:
    return (
        f"Failed to obtain '{key}' ({spec.filename}): {reason}\n"
        f"Manual placement fallback:\n"
        f"  1. Download from DepMap / PRISM portal: {DEPMAP_PORTAL_URL}\n"
        f"     (DepMap release: {depmap_release}, PRISM release: {prism_release})\n"
        f"  2. Save the file to: {dest}\n"
        f"  3. Re-run with `--steps fetch preprocess targets drugs report` or skip fetch."
    )


def build_surfaceome_cbioportal_panel(
    config: PipelineConfig,
    base_dir: Path,
    *,
    max_total_genes: int = 235,
) -> list[str]:
    """Compute the Pillar 1 surfaceome gene panel from local GTEx/HPA/DepMap inputs."""
    from sarcoma_drug_discovery.analyze_therapeutic_window import (
        DEFAULT_GTEX_FILENAME,
        DEFAULT_HPA_PROTEINATLAS_FILENAME,
        DEFAULT_HPA_SUBCELLULAR_FILENAME,
        load_depmap_sarcoma_expression,
        load_hpa_surfaceome_annotations,
        parse_gtex_gct,
        screen_depmap_surfaceome,
        select_part_a_genes,
        select_surfaceome_cbioportal_panel,
        summarize_gtex_tissues,
    )

    raw_dir = base_dir / "data" / "raw"
    results_dir = base_dir / "results"
    gtex_path = raw_dir / (config.data.files.gtex_median_tpm.filename or DEFAULT_GTEX_FILENAME)
    pa_path = raw_dir / (config.data.files.hpa_proteinatlas.filename or DEFAULT_HPA_PROTEINATLAS_FILENAME)
    sub_path = raw_dir / (config.data.files.hpa_subcellular.filename or DEFAULT_HPA_SUBCELLULAR_FILENAME)
    model_path = raw_dir / (config.data.files.model.filename or "Model.csv")
    expr_path = raw_dir / (
        config.data.files.omics_expression.filename
        or "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    ce_path = raw_dir / (
        config.data.files.common_essentials.filename
        or "CRISPRInferredCommonEssentials.csv"
    )
    required = [gtex_path, pa_path, sub_path, model_path, expr_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise DataFetchError(
            f"Cannot build surfaceome cBioPortal panel; missing local inputs: {missing}"
        )

    gtex_summary = summarize_gtex_tissues(parse_gtex_gct(gtex_path))
    hpa_surf = load_hpa_surfaceome_annotations(pa_path, sub_path)
    depmap_expr, subtype_models, _ = load_depmap_sarcoma_expression(model_path, expr_path)
    part_a_sources = select_part_a_genes(results_dir, ce_path, top_n_per_subtype=5)
    screen_df = screen_depmap_surfaceome(depmap_expr, subtype_models, hpa_surf, gtex_summary)
    return select_surfaceome_cbioportal_panel(
        screen_df,
        part_a_genes=sorted(part_a_sources.keys()),
        max_total_genes=max_total_genes,
    )


def fetch_all_data(
    config: PipelineConfig,
    base_dir: Path,
    *,
    force: bool = False,
) -> dict[str, dict[str, object]]:
    """Fetch (if URLs configured) and validate all configured raw input files."""
    raw_dir = base_dir / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    file_specs: list[tuple[str, FileSpec, bool, bool]] = [
        ("model", config.data.files.model, True, False),
        ("crispr_effect", config.data.files.crispr_effect, True, True),
        ("common_essentials", config.data.files.common_essentials, True, False),
        ("prism_matrix", config.data.files.prism_matrix, True, True),
        ("prism_meta", config.data.files.prism_meta, True, False),
        ("prism_secondary", config.data.files.prism_secondary, False, False),
        ("repurposing_hub_drugs", config.data.files.repurposing_hub_drugs, False, False),
        ("repurposing_hub_samples", config.data.files.repurposing_hub_samples, False, False),
        ("omics_expression", config.data.files.omics_expression, False, True),
        ("omics_mutations_damaging", config.data.files.omics_mutations_damaging, False, True),
        ("omics_mutations_hotspot", config.data.files.omics_mutations_hotspot, False, True),
        ("omics_cn", config.data.files.omics_cn, False, True),
        ("omics_fusion", config.data.files.omics_fusion, False, False),
        ("ctrp_v2", config.data.files.ctrp_v2, False, False),
        ("gdsc2", config.data.files.gdsc2, False, False),
        ("gdsc1", config.data.files.gdsc1, False, False),
        ("tcga_sarc_tarball", config.data.files.tcga_sarc_tarball, False, False),
        ("target_os_tarball", config.data.files.target_os_tarball, False, False),
        ("gtex_median_tpm", config.data.files.gtex_median_tpm, False, False),
        ("hpa_proteinatlas", config.data.files.hpa_proteinatlas, False, False),
        ("hpa_normal_ihc", config.data.files.hpa_normal_ihc, False, False),
        ("hpa_subcellular", config.data.files.hpa_subcellular, False, False),
        ("tcga_surfaceome_tarball", config.data.files.tcga_surfaceome_tarball, False, False),
        ("target_os_surfaceome_tarball", config.data.files.target_os_surfaceome_tarball, False, False),
    ]

    surfaceome_panel_cache: list[str] | None = None
    manifest: dict[str, dict[str, object]] = {}
    errors: list[str] = []

    for key, spec, required, is_matrix in file_specs:
        if not spec.filename:
            if required:
                errors.append(f"Config missing filename for required input '{key}'.")
            continue

        dest = raw_dir / spec.filename
        if dest.exists() and not force:
            logger.info("Skipping existing file for '%s': %s", key, dest)
        elif spec.url:
            try:
                if "/api/studies/" in spec.url and dest.name.endswith(".tar.gz"):
                    if key in {"tcga_surfaceome_tarball", "target_os_surfaceome_tarball"}:
                        if surfaceome_panel_cache is None:
                            surfaceome_panel_cache = build_surfaceome_cbioportal_panel(
                                config, base_dir
                            )
                        req_genes: Sequence[str] = surfaceome_panel_cache
                    else:
                        from sarcoma_drug_discovery.analyze_patient_cohort import (
                            get_patient_cohort_required_genes,
                        )

                        req_genes = get_patient_cohort_required_genes(config)
                    logger.info(
                        "Fetching cBioPortal study bundle '%s' (%d genes) from %s -> %s",
                        key,
                        len(req_genes),
                        spec.url,
                        dest,
                    )
                    download_cbioportal_study_tarball(
                        spec.url,
                        dest,
                        req_genes,
                        expected_sha256=spec.sha256,
                    )
                else:
                    logger.info("Downloading '%s' from %s -> %s", key, spec.url, dest)
                    download_file_atomic(
                        spec.url,
                        dest,
                        expected_sha256=spec.sha256,
                    )
            except Exception as exc:
                msg = _manual_placement_message(
                    key,
                    spec,
                    dest,
                    config.data.depmap_release,
                    config.data.prism_release,
                    str(exc),
                )
                if required:
                    errors.append(msg)
                    continue
                logger.warning("Optional file '%s' skipped: %s", key, exc)
                continue
        else:
            if not dest.exists():
                msg = _manual_placement_message(
                    key,
                    spec,
                    dest,
                    config.data.depmap_release,
                    config.data.prism_release,
                    "No download URL configured and file not found locally.",
                )
                if required:
                    errors.append(msg)
                    continue
                logger.info("Optional file '%s' not configured/present; skipping.", key)
                continue

        try:
            cols = validate_csv_file(dest, spec, is_matrix=is_matrix)
        except Exception as exc:
            msg = _manual_placement_message(
                key,
                spec,
                dest,
                config.data.depmap_release,
                config.data.prism_release,
                f"Validation failed: {exc}",
            )
            if required:
                errors.append(msg)
                continue
            logger.warning("Optional file '%s' failed validation: %s", key, exc)
            continue

        manifest[key] = {
            "filename": spec.filename,
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "sha256": compute_sha256(dest),
            "n_columns_preview": len(cols),
        }

    if errors:
        raise DataFetchError("\n\n".join(errors))

    return manifest
