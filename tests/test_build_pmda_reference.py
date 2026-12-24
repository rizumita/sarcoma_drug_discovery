"""Unit tests for KEGG DRUG -> data/reference/pmda_approved.csv builder."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sarcoma_drug_discovery.build_pmda_reference import (
    build_pmda_reference_table,
    parse_kegg_drug_entry,
)
from sarcoma_drug_discovery.drug_approval import load_local_reference
from tests.conftest import build_test_config

_ENTRY_OLAPARIB = """ENTRY       D09730                      Drug
NAME        Olaparib (JAN/USAN/INN);
            Lynparza (TN)
REMARK      Therapeutic category: 4291
            ATC code: L01XK01
            Product: D09730<JP/US>
EFFICACY    Antineoplastic, PARP inhibitor
  DISEASE   Ovarian cancer [DS:H00027]
            Breast cancer (BRCA mutated, HER2 negative) [DS:H00031]
///
"""

_ENTRY_THIOGUANINE = """ENTRY       D06109                      Drug
NAME        Thioguanine (USP);
            Tabloid (TN)
REMARK      ATC code: L01BB03
            Product (DG00684): D06109<US>
EFFICACY    Antineoplastic, Antimetabolite
  DISEASE   Acute nonlymphocytic leukemias [DS:H00003]
///
"""

_ENTRY_CICLOPIROX = """ENTRY       D01364                      Drug
NAME        Ciclopirox olamine (JAN/USP);
            Loprox (TN)
REMARK      ATC code: D01AE14
            Product (DG00374): D03488<US> D01364<US>
EFFICACY    Antifungal
  DISEASE   Tinea pedis [DS:H01316]
///
"""

_ENTRY_FLUTEMETAMOL = """ENTRY       D10231                      Drug
NAME        Flutemetamol F 18 (USAN);
            Vizamyl (TN)
REMARK      Therapeutic category: 4300
            ATC code: V09AX04
            Product: D10231<JP/US>
EFFICACY    Diagnostic
///
"""

_ENTRY_DOXORUBICIN = """ENTRY       D01275                      Drug
NAME        Doxorubicin hydrochloride (JP19/USP);
            Adriacin (TN)
REMARK      Therapeutic category: 4235
            ATC code: L01DB01
            Product (DG00691): D01275<JP/US>
EFFICACY    Antineoplastic, Topoisomerase II inhibitor
  DISEASE   Soft tissue sarcoma [DS:H00051]
///
"""


def test_parse_kegg_drug_entry_rules() -> None:
    ola = parse_kegg_drug_entry(_ENTRY_OLAPARIB)
    assert ola["kegg_id"] == "D09730"
    assert ola["pmda_approved"] is True
    assert ola["is_oncology"] is True
    assert ola["is_sarcoma_approved"] is False
    assert ola["route"] == ""
    assert "Ovarian cancer" in ola["approved_indications"]
    assert "[DS:" not in ola["approved_indications"]

    # <US> only -> NOT PMDA approved
    tg = parse_kegg_drug_entry(_ENTRY_THIOGUANINE)
    assert tg["pmda_approved"] is False
    assert tg["is_oncology"] is True

    # (JAN/USP) in NAME alone must NOT mark PMDA approved when Product is <US>
    cic = parse_kegg_drug_entry(_ENTRY_CICLOPIROX)
    assert cic["pmda_approved"] is False
    assert cic["is_oncology"] is False

    # 4300 Diagnostic -> route="diagnostic"
    flu = parse_kegg_drug_entry(_ENTRY_FLUTEMETAMOL)
    assert flu["pmda_approved"] is True
    assert flu["route"] == "diagnostic"

    # Soft tissue sarcoma -> is_sarcoma_approved=True
    dox = parse_kegg_drug_entry(_ENTRY_DOXORUBICIN)
    assert dox["pmda_approved"] is True
    assert dox["is_oncology"] is True
    assert dox["is_sarcoma_approved"] is True


class _FakeResp:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


class _FakeSession:
    def get(self, url: str, timeout: float = 30.0) -> _FakeResp:
        if url.endswith("/list/drug"):
            return _FakeResp(
                "\n".join(
                    [
                        "D09730\tOlaparib (JAN/USAN/INN); Lynparza (TN)",
                        "D06109\tThioguanine (USP); Tabloid (TN)",
                        "D01275\tDoxorubicin hydrochloride (JP19/USP); Adriacin (TN)",
                    ]
                )
            )
        if "/get/" in url:
            return _FakeResp(_ENTRY_OLAPARIB + _ENTRY_THIOGUANINE + _ENTRY_DOXORUBICIN)
        raise AssertionError(f"Unexpected URL: {url}")


def test_build_pmda_reference_table_and_load_local_reference(tmp_path: Path) -> None:
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    pd.DataFrame(
        [
            {"drug_name_norm": "olaparib", "clinical_phase_raw": "Launched", "inchikey": "IK-OLA"},
            {"drug_name_norm": "thioguanine", "clinical_phase_raw": "Launched", "inchikey": "IK-TG"},
            {"drug_name_norm": "doxorubicin", "clinical_phase_raw": "Launched", "inchikey": "IK-DOX"},
            {"drug_name_norm": "earlyprobe", "clinical_phase_raw": "Preclinical", "inchikey": "IK-EP"},
        ]
    ).to_csv(proc / "prism_meta.csv", index=False)

    cfg = build_test_config()
    out_df, meta = build_pmda_reference_table(
        cfg,
        tmp_path,
        sleep_seconds=0.0,
        session=_FakeSession(),
    )
    assert meta["output_rows"] == 3
    assert meta["pmda_approved_count"] == 2
    assert meta["sarcoma_approved_count"] == 1
    assert "earlyprobe" not in set(out_df["drug_name"])

    ref_by_ik, ref_by_name = load_local_reference(tmp_path / "data" / "reference" / "pmda_approved.csv")
    assert ref_by_ik["IK-OLA"]["pmda_approved"] is True
    assert ref_by_ik["IK-TG"]["pmda_approved"] is False
    assert ref_by_name["doxorubicin"]["is_sarcoma_approved"] is True


_ENTRY_KAPOSI = """ENTRY       D05333                      Drug
NAME        Paclitaxel (JP19/USP/INN);
            Taxol (TN)
REMARK      Therapeutic category: 4240
            ATC code: L01CD01
            Product: D05333<JP/US>
EFFICACY    Antineoplastic, Tubulin polymerization inhibitor
  DISEASE   Breast cancer [DS:H00031]
            AIDS-related Kaposi's sarcoma [DS:H00049]
///
"""

_ENTRY_LEUCOVORIN = """ENTRY       D01264                      Drug
NAME        Leucovorin calcium (USP);
            Wellcovorin (TN)
REMARK      Therapeutic category: 3929
            Product: D01264<JP/US>
EFFICACY    Antidote (antifolate)
  DISEASE   Osteosarcoma [DS:H00050]
            Colorectal cancer [DS:H00020]
///
"""

_ENTRY_NIRAPARIB_BASE = """ENTRY       D10140                      Drug
NAME        Niraparib (USAN)
EFFICACY    Antineoplastic, PARP inhibitor
///
"""

_ENTRY_NIRAPARIB_SALT = """ENTRY       D11895                      Drug
NAME        Niraparib tosylate (USAN);
            Niraparib tosilate hydrate (JAN)
REMARK      Therapeutic category: 4291
            Product: D11895<JP/US>
EFFICACY    Antineoplastic, PARP inhibitor
  DISEASE   Ovarian cancer [DS:H00027]
///
"""


def test_kaposi_and_antidote_not_flagged_as_sarcoma_approved() -> None:
    pac = parse_kegg_drug_entry(_ENTRY_KAPOSI)
    assert pac["is_oncology"] is True
    assert pac["is_sarcoma_approved"] is False

    leu = parse_kegg_drug_entry(_ENTRY_LEUCOVORIN)
    assert leu["is_sarcoma_approved"] is False


def test_hyphen_synonym_matching_and_disease_only_aggregation(tmp_path: Path) -> None:
    class _SynSession:
        def get(self, url: str, timeout: float = 30.0) -> _FakeResp:
            if url.endswith("/list/drug"):
                return _FakeResp(
                    "\n".join(
                        [
                            "D01275\tDactinomycin (JP19/USP/INN)",
                            "D10140\tNiraparib (USAN)",
                            "D11895\tNiraparib tosilate hydrate (JAN)",
                        ]
                    )
                )
            if "/get/" in url:
                return _FakeResp(_ENTRY_DOXORUBICIN.replace("D01275", "D01275") + _ENTRY_NIRAPARIB_BASE + _ENTRY_NIRAPARIB_SALT)
            raise AssertionError(f"Unexpected URL: {url}")

    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "drug_name_norm": "actinomycin-d",
                "clinical_phase_raw": "Launched",
                "inchikey": "IK-ACTD",
                "synonyms": "ACTINOMYCIN-D, dactinomycin",
            },
            {
                "drug_name_norm": "niraparib",
                "clinical_phase_raw": "Launched",
                "inchikey": "IK-NIRA",
                "synonyms": "",
            },
            {
                "drug_name_norm": "dactinomycin-hyphen",
                "clinical_phase_raw": "Phase 2",
                "inchikey": "",
                "synonyms": "dactinomycin",
            },
        ]
    ).to_csv(proc / "prism_meta.csv", index=False)

    cfg = build_test_config()
    out_df, meta = build_pmda_reference_table(cfg, tmp_path, sleep_seconds=0.0, session=_SynSession())
    assert meta["matched_via_synonym"] >= 1
    assert "actinomycin-d" in set(out_df["drug_name"])
    assert "dactinomycin-hyphen" in set(out_df["drug_name"])

    nira = out_df[out_df["drug_name"] == "niraparib"].iloc[0]
    assert nira["approved_indications"] == "Ovarian cancer"
    assert "Antineoplastic" not in nira["approved_indications"]
    assert "PARP inhibitor" not in nira["approved_indications"]
