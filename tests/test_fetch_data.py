"""Unit tests for Step 1 fetch_data utilities and validation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from sarcoma_drug_discovery.fetch_data import (
    DataFetchError,
    compute_sha256,
    download_file_atomic,
    fetch_all_data,
    validate_csv_file,
)
from tests.conftest import build_test_config


class _FakeStreamResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 1024):
        yield from self._chunks


def test_download_file_atomic_and_sha256(tmp_path: Path) -> None:
    payload = b"ModelID,OncotreeLineage\nACH-1,Bone\n"
    dest = tmp_path / "Model.csv"

    with patch(
        "sarcoma_drug_discovery.fetch_data.requests.get",
        return_value=_FakeStreamResponse([payload[:10], payload[10:]]),
    ):
        download_file_atomic("https://example.invalid/Model.csv", dest)

    assert dest.exists()
    assert not dest.with_suffix(".csv.part").exists()
    assert dest.read_bytes() == payload
    digest = compute_sha256(dest)

    # Checksum mismatch must fail and clean up .part file
    dest2 = tmp_path / "Model2.csv"
    with patch(
        "sarcoma_drug_discovery.fetch_data.requests.get",
        return_value=_FakeStreamResponse([payload]),
    ):
        with pytest.raises(DataFetchError, match="SHA-256 mismatch"):
            download_file_atomic(
                "https://example.invalid/Model.csv",
                dest2,
                expected_sha256="0" * 64,
            )
    assert not dest2.exists()
    assert not dest2.with_suffix(".csv.part").exists()

    # Empty response must fail and clean up .part file
    dest3 = tmp_path / "Empty.csv"
    with patch(
        "sarcoma_drug_discovery.fetch_data.requests.get",
        return_value=_FakeStreamResponse([]),
    ):
        with pytest.raises(DataFetchError, match="empty"):
            download_file_atomic("https://example.invalid/Empty.csv", dest3)
    assert not dest3.exists()
    assert not dest3.with_suffix(".csv.part").exists()
    assert len(digest) == 64


def test_validate_csv_and_tsv_with_comment_lines(tmp_path: Path) -> None:
    cfg = build_test_config()
    txt_path = tmp_path / "repurposing_drugs.txt"
    txt_path.write_text(
        "!comment line\npert_iname\tclinical_phase\nimatinib\tLaunched\n",
        encoding="utf-8",
    )
    cols = validate_csv_file(txt_path, cfg.data.files.repurposing_hub_drugs)
    assert cols == ["pert_iname", "clinical_phase"]

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("ModelID,WrongCol\nACH-1,X\n", encoding="utf-8")
    with pytest.raises(DataFetchError, match="missing required columns"):
        validate_csv_file(bad_csv, cfg.data.files.model)


def test_fetch_all_data_manual_fallback_message(tmp_path: Path) -> None:
    cfg = build_test_config()
    with pytest.raises(DataFetchError, match="Manual placement fallback"):
        fetch_all_data(cfg, tmp_path)
