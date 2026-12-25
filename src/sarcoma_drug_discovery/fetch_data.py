"""Step 1: Download and validate DepMap/PRISM raw input files."""

from __future__ import annotations

import hashlib
import logging
import os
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

    if path.suffix.lower() in {".rds", ".xlsx", ".xls"}:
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
    ]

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
