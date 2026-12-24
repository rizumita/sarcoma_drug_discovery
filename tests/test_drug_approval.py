"""Unit tests for Step 4b FDA/PMDA approval lookup, caching, and offline fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from sarcoma_drug_discovery.drug_approval import (
    ApprovalCache,
    enrich_drug_approval,
    normalize_clinical_phase,
)
from tests.conftest import build_test_config


class _FakeResponse:
    def __init__(self, payload: Any = None, text: str = "", status_code: int = 200) -> None:
        self._payload = payload or {}
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._payload


class _MockSession:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, params=None, timeout=10.0):
        self.calls.append((url, params))
        return self.handler(url, params)


def test_normalize_clinical_phase() -> None:
    assert normalize_clinical_phase("Launched") == ("Approved", True, False)
    assert normalize_clinical_phase("Phase 4") == ("Approved", True, False)
    assert normalize_clinical_phase("Withdrawn") == ("Withdrawn", False, True)
    assert normalize_clinical_phase("Launched; Withdrawn") == ("Withdrawn", False, True)
    assert normalize_clinical_phase("Phase 3") == ("Phase 3", False, False)
    assert normalize_clinical_phase("Phase 2") == ("Phase 2", False, False)
    assert normalize_clinical_phase("Phase 1") == ("Phase 1", False, False)
    assert normalize_clinical_phase("Preclinical") == ("Preclinical", False, False)
    assert normalize_clinical_phase("") == ("Unknown", False, False)


def test_cache_ttl_behavior(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    cache = ApprovalCache(cache_path, ttl_days=7)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cache.set("inchikey:ABC", {"chembl": {"fda_approved": True}}, now=t0)
    cache.save()

    reloaded = ApprovalCache(cache_path, ttl_days=7)
    assert reloaded.get("inchikey:ABC", now=t0 + timedelta(days=3)) is not None
    assert reloaded.get("inchikey:ABC", now=t0 + timedelta(days=10)) is None


def test_api_promotes_phase3_to_approved_and_uses_cache(tmp_path: Path) -> None:
    ref_dir = tmp_path / "data" / "reference"
    ref_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "drug_name": "newpmda",
                "inchikey": "IK-NEW-PMDA",
                "pmda_approved": True,
                "approved_indications": "gastric cancer",
                "is_oncology": True,
                "is_sarcoma_approved": False,
                "route": "oral",
            }
        ]
    ).to_csv(ref_dir / "pmda_approved.csv", index=False)

    df = pd.DataFrame(
        [
            {
                "drug_name": "trial_to_fda",
                "drug_name_norm": "trial_to_fda",
                "inchikey": "IK-PROMOTE",
                "smiles": "CCO",
                "clinical_phase_raw": "Phase 3",
                "indication": "solid tumor",
                "moa": "kinase inhibitor",
                "route": "oral",
                "fdr": 0.01,
                "p_value": 0.001,
                "mean_diff": -1.0,
            },
            {
                "drug_name": "newpmda",
                "drug_name_norm": "newpmda",
                "inchikey": "IK-NEW-PMDA",
                "smiles": "",
                "clinical_phase_raw": "Phase 2",
                "indication": "",
                "moa": "inhibitor",
                "route": "",
                "fdr": 0.01,
                "p_value": 0.001,
                "mean_diff": -1.2,
            },
            {
                "drug_name": "oldwithdrawn",
                "drug_name_norm": "oldwithdrawn",
                "inchikey": "IK-WD",
                "smiles": "",
                "clinical_phase_raw": "Withdrawn",
                "indication": "pain",
                "moa": "inhibitor",
                "route": "oral",
                "fdr": 0.001,
                "p_value": 0.0001,
                "mean_diff": -2.0,
            },
        ]
    )

    def _handler(url: str, params):
        if "chembl" in url:
            if params and params.get("molecule_structures__standard_inchi_key__exact") == "IK-PROMOTE":
                return _FakeResponse(
                    {
                        "molecules": [
                            {
                                "molecule_chembl_id": "CHEMBL999",
                                "max_phase": 4.0,
                                "withdrawn_flag": False,
                            }
                        ]
                    }
                )
            return _FakeResponse({"molecules": []})
        if "kegg" in url and "newpmda" in url:
            return _FakeResponse(text="dr:D99999\tnewpmda; alias\n")
        return _FakeResponse(text="")

    cfg = build_test_config(enable_chembl_api=True, enable_kegg_api=True)
    session = _MockSession(_handler)
    out1, stats1 = enrich_drug_approval(df, cfg, tmp_path, session=session)

    promoted = out1[out1["drug_name"] == "trial_to_fda"].iloc[0]
    assert bool(promoted["is_approved"]) is True
    assert promoted["clinical_phase_norm"] == "Approved"
    assert promoted["clinical_phase_raw"] == "Phase 3"
    assert promoted["clinical_repurposing_status"] == "fda_approved_jp_unapproved"
    assert "chembl" in promoted["approval_source"]

    jp_drug = out1[out1["drug_name"] == "newpmda"].iloc[0]
    assert bool(jp_drug["pmda_approved"]) is True
    assert bool(jp_drug["is_approved"]) is True
    assert jp_drug["clinical_repurposing_status"] == "jp_approved_offlabel"

    wd = out1[out1["drug_name"] == "oldwithdrawn"].iloc[0]
    assert bool(wd["is_withdrawn"]) is True
    assert bool(wd["is_approved"]) is False
    assert stats1["n_promoted_approved"] == 2

    # Second run must hit cache instead of calling API again.
    session2 = _MockSession(_handler)
    _, stats2 = enrich_drug_approval(df, cfg, tmp_path, session=session2)
    assert stats2["n_cache_hits"] == stats1["n_api_looked_up"]
    assert len(session2.calls) == 0


def test_offline_api_fallback_does_not_raise(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "drug_name": "doxorubicin",
                "drug_name_norm": "doxorubicin",
                "inchikey": "IK-DOX",
                "smiles": "",
                "clinical_phase_raw": "Launched",
                "indication": "sarcoma",
                "moa": "topoisomerase inhibitor",
                "route": "iv",
                "fdr": 0.005,
                "p_value": 0.0005,
                "mean_diff": -1.5,
            }
        ]
    )

    def _fail_handler(url: str, params):
        raise requests.ConnectionError("Network offline")

    cfg = build_test_config(enable_chembl_api=True, enable_kegg_api=True)
    out, _ = enrich_drug_approval(df, cfg, tmp_path, session=_MockSession(_fail_handler))
    row = out.iloc[0]
    assert bool(row["is_approved"]) is True
    assert row["clinical_repurposing_status"] == "known_sarcoma_standard"
    assert row["approval_source"] == "clinical_phase"
    assert row["fda_status"] == "unchecked"
    assert row["pmda_status"] == "unchecked"


def test_tristate_status_and_chembl_topical_or_diagnostic_flags(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "drug_name": "tracer_pet",
                "drug_name_norm": "tracer_pet",
                "inchikey": "IK-TRACER",
                "smiles": "",
                "clinical_phase_raw": "",
                "indication": "",
                "moa": "",
                "route": "",
                "fdr": 0.01,
                "p_value": 0.001,
                "mean_diff": -0.8,
            },
            {
                "drug_name": "cream_only",
                "drug_name_norm": "cream_only",
                "inchikey": "IK-CREAM",
                "smiles": "",
                "clinical_phase_raw": "Launched",
                "indication": "skin",
                "moa": "inhibitor",
                "route": "",
                "fdr": 0.01,
                "p_value": 0.001,
                "mean_diff": -0.9,
            },
        ]
    )

    def _handler(url: str, params):
        ik = (params or {}).get("molecule_structures__standard_inchi_key__exact")
        if ik == "IK-TRACER":
            return _FakeResponse(
                {
                    "molecules": [
                        {
                            "molecule_chembl_id": "CHEMBL-TR",
                            "max_phase": 4.0,
                            "withdrawn_flag": False,
                            "therapeutic_flag": False,
                            "topical": False,
                            "oral": False,
                            "parenteral": True,
                        }
                    ]
                }
            )
        if ik == "IK-CREAM":
            return _FakeResponse(
                {
                    "molecules": [
                        {
                            "molecule_chembl_id": "CHEMBL-CR",
                            "max_phase": 4.0,
                            "withdrawn_flag": False,
                            "therapeutic_flag": True,
                            "topical": True,
                            "oral": False,
                            "parenteral": False,
                        }
                    ]
                }
            )
        return _FakeResponse({"molecules": []})

    cfg = build_test_config(enable_chembl_api=True, enable_kegg_api=False)
    out, _ = enrich_drug_approval(df, cfg, tmp_path, session=_MockSession(_handler))

    tracer = out[out["drug_name"] == "tracer_pet"].iloc[0]
    assert bool(tracer["is_topical_or_non_systemic"]) is True
    assert tracer["fda_status"] == "approved"
    assert tracer["pmda_status"] == "unchecked"
    assert tracer["clinical_repurposing_status"] == "fda_approved_jp_unchecked"

    cream = out[out["drug_name"] == "cream_only"].iloc[0]
    assert bool(cream["is_topical_or_non_systemic"]) is True


def test_missing_row_in_pmda_reference_stays_unchecked(tmp_path: Path) -> None:
    ref_dir = tmp_path / "data" / "reference"
    ref_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "drug_name": "known-drug",
                "inchikey": "IK-KNOWN",
                "pmda_approved": True,
                "approved_indications": "Ovarian cancer",
                "is_oncology": True,
                "is_sarcoma_approved": False,
                "route": "",
            }
        ]
    ).to_csv(ref_dir / "pmda_approved.csv", index=False)

    df = pd.DataFrame(
        [
            # Hyphen/space normalized match against "known-drug" -> MUST hit!
            {
                "drug_name": "known drug",
                "drug_name_norm": "known drug",
                "inchikey": "",
                "smiles": "",
                "clinical_phase_raw": "Launched",
                "indication": "",
                "moa": "inhibitor",
                "route": "",
                "fdr": 0.01,
                "p_value": 0.001,
                "mean_diff": -1.0,
            },
            # Missing from pmda_approved.csv -> MUST stay "unchecked", NOT "not_approved"
            {
                "drug_name": "unlisteddrug",
                "drug_name_norm": "unlisteddrug",
                "inchikey": "IK-UNLISTED",
                "smiles": "",
                "clinical_phase_raw": "Launched",
                "indication": "",
                "moa": "inhibitor",
                "route": "",
                "fdr": 0.01,
                "p_value": 0.001,
                "mean_diff": -1.0,
            },
        ]
    )

    cfg = build_test_config(enable_chembl_api=False, enable_kegg_api=False)
    out, _ = enrich_drug_approval(df, cfg, tmp_path)

    known = out[out["drug_name"] == "known drug"].iloc[0]
    assert known["pmda_status"] == "approved"
    assert bool(known["pmda_approved"]) is True

    unlisted = out[out["drug_name"] == "unlisteddrug"].iloc[0]
    assert unlisted["pmda_status"] == "unchecked"
    assert bool(unlisted["pmda_approved"]) is False
