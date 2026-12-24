"""Unit tests for clinical PK reference builder and PK feasibility evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarcoma_drug_discovery.analyze_pk import (
    enrich_drugs_with_pk,
    load_pk_reference,
    run_analyze_pk,
)
from sarcoma_drug_discovery.build_pk_reference import (
    build_pk_reference_table,
    parse_liston_davis_xml,
    parse_protein_binding,
)
from sarcoma_drug_discovery.generate_report import _fmt_cmax_ratio, _fmt_pk_tier_display
from tests.conftest import build_test_config


@pytest.mark.parametrize(
    ("raw", "exp_est", "exp_min", "exp_max", "exp_upper"),
    [
        ("95%", 0.05, 0.05, 0.05, False),
        ("60–90%", 0.25, 0.10, 0.40, False),
        (">99%", 0.01, 0.0, 0.01, True),
        ("<5%", 0.975, 0.95, 1.0, False),
        ("negligible", 1.0, 1.0, 1.0, False),
        ("0%", 1.0, 1.0, 1.0, False),
        ("approx 35%", 0.65, 0.65, 0.65, False),
        ("55% (+)-(R); 66%", 0.395, 0.34, 0.45, False),
    ],
)
def test_parse_protein_binding_valid_formats(
    raw: str, exp_est: float, exp_min: float, exp_max: float, exp_upper: bool
) -> None:
    est, lo, hi, upper = parse_protein_binding(raw)
    assert est == pytest.approx(exp_est, abs=1e-6)
    assert lo == pytest.approx(exp_min, abs=1e-6)
    assert hi == pytest.approx(exp_max, abs=1e-6)
    assert upper is exp_upper


@pytest.mark.parametrize("raw", ["-", "n/a*", "extensive", "", None])
def test_parse_protein_binding_missing_formats(raw: str | None) -> None:
    est, lo, hi, upper = parse_protein_binding(raw)
    assert np.isnan(est) and np.isnan(lo) and np.isnan(hi) and upper is False


def test_parse_liston_davis_xml_handles_bloq_metabolites_liposomal_and_dups() -> None:
    xml = b"""
    <article>
      <body>
        <table-wrap id="T1">
          <table>
            <tr><th>Generic</th><th>Brand</th><th>Dose</th><th>Unit</th><th>Route</th><th>inf</th><th>Cmax(uM)</th><th>Cmax(ng)</th><th>AUC</th><th>Tmax</th><th>T1/2</th><th>PPB</th></tr>
            <tr><td>Doxorubicin</td><td>Adriamycin</td><td>60</td><td>mg/m2</td><td>IV</td><td>5 min</td><td>6.73</td><td>3660</td><td>-</td><td>-</td><td>-</td><td>75%</td></tr>
            <tr><td>Doxorubicin (liposomal)</td><td>Doxil</td><td>20</td><td>mg/m2</td><td>IV</td><td>30 min</td><td>15.34</td><td>8340</td><td>-</td><td>-</td><td>-</td><td>70%</td></tr>
            <tr><td>TestDup</td><td>Low</td><td>10</td><td>mg</td><td>PO</td><td>-</td><td>1.0</td><td>100</td><td>-</td><td>-</td><td>-</td><td>50%</td></tr>
            <tr><td>TestDup</td><td>High</td><td>50</td><td>mg</td><td>PO</td><td>-</td><td>5.0</td><td>500</td><td>-</td><td>-</td><td>-</td><td>50%</td></tr>
            <tr><td>SkipBloq</td><td>None</td><td>10</td><td>mg</td><td>PO</td><td>-</td><td>BLOQ</td><td>BLOQ</td><td>-</td><td>-</td><td>-</td><td>50%</td></tr>
          </table>
        </table-wrap>
        <table-wrap id="T2">
          <table>
            <tr><th>Generic</th><th>Brand</th><th>Dose</th><th>Unit</th><th>Route</th><th>inf</th><th>Cmax(uM)</th><th>Cmax(ng)</th><th>AUC</th><th>Tmax</th><th>T1/2</th><th>PPB</th></tr>
            <tr><td>* SN-38</td><td>(Camptosar)</td><td>as above</td><td></td><td>IV</td><td>-</td><td>0.143</td><td>56</td><td>-</td><td>-</td><td>-</td><td>95%</td></tr>
          </table>
        </table-wrap>
      </body>
    </article>
    """
    rows = parse_liston_davis_xml(xml)
    by_name = {r["drug_name"].lower(): r for r in rows}
    assert "skipbloq" not in by_name
    assert by_name["doxorubicin"]["total_cmax_uM"] == pytest.approx(6.73)
    assert by_name["doxorubicin"]["unbound_cmax_uM"] == pytest.approx(6.73 * 0.25)
    assert by_name["doxorubicin (liposomal)"]["total_cmax_uM"] == pytest.approx(15.34)
    assert by_name["testdup"]["total_cmax_uM"] == pytest.approx(5.0)
    assert by_name["sn-38"]["notes"] == "Active metabolite"
    assert by_name["sn-38"]["unbound_cmax_uM"] == pytest.approx(0.143 * 0.05)


def test_enrich_drugs_with_pk_censoring_upper_bounds_synonyms_and_idempotency(tmp_path: Path) -> None:
    cfg = build_test_config()
    ref_path = tmp_path / "clinical_pk_cmax.csv"
    pd.DataFrame(
        [
            {
                "drug_name": "melphalan",
                "synonyms": "",
                "dose_regimen": "20 mg/m2",
                "route": "IV",
                "total_cmax_uM": 9.17,
                "ppb_raw": "60–90%",
                "fu_est": 0.25,
                "is_fu_upper_bound": False,
                "unbound_cmax_uM": 2.2925,
                "source": "PMC5511563",
                "notes": "",
            },
            {
                "drug_name": "talazoparib",
                "synonyms": "",
                "dose_regimen": "1 mg QD",
                "route": "PO",
                "total_cmax_uM": 0.0431,
                "ppb_raw": "74%",
                "fu_est": 0.26,
                "is_fu_upper_bound": False,
                "unbound_cmax_uM": 0.0112,
                "source": "FDA",
                "notes": "",
            },
            {
                "drug_name": "olaparib",
                "synonyms": "",
                "dose_regimen": "400 mg",
                "route": "PO",
                "total_cmax_uM": 13.1,
                "ppb_raw": "82%",
                "fu_est": 0.18,
                "is_fu_upper_bound": False,
                "unbound_cmax_uM": 2.358,
                "source": "PMC5511563",
                "notes": "",
            },
            {
                "drug_name": "eltrombopag",
                "synonyms": "",
                "dose_regimen": "75 mg QD",
                "route": "PO",
                "total_cmax_uM": 28.7,
                "ppb_raw": ">99%",
                "fu_est": 0.01,
                "is_fu_upper_bound": True,
                "unbound_cmax_uM": 0.287,
                "source": "FDA",
                "notes": "",
            },
            {
                "drug_name": "curcumin",
                "synonyms": "",
                "dose_regimen": "oral",
                "route": "PO",
                "total_cmax_uM": 0.0027,
                "ppb_raw": ">95%",
                "fu_est": 0.05,
                "is_fu_upper_bound": True,
                "unbound_cmax_uM": 0.000135,
                "source": "review",
                "notes": "",
            },
            {
                "drug_name": "nifuroxazide",
                "synonyms": "",
                "dose_regimen": "oral",
                "route": "PO",
                "total_cmax_uM": np.nan,
                "ppb_raw": "-",
                "fu_est": np.nan,
                "is_fu_upper_bound": False,
                "unbound_cmax_uM": np.nan,
                "source": "clin",
                "notes": "GI-restricted oral antibacterial; negligible systemic absorption",
            },
            {
                "drug_name": "voreloxin",
                "synonyms": "vosaroxin|sns-595",
                "dose_regimen": "90 mg/m2",
                "route": "IV",
                "total_cmax_uM": 9.2,
                "ppb_raw": "94.5%",
                "fu_est": 0.055,
                "is_fu_upper_bound": False,
                "unbound_cmax_uM": 0.506,
                "source": "Phase 1/2",
                "notes": "",
            },
            {
                "drug_name": "sn-38",
                "synonyms": "",
                "dose_regimen": "IV",
                "route": "IV",
                "total_cmax_uM": 0.143,
                "ppb_raw": "95%",
                "fu_est": 0.05,
                "is_fu_upper_bound": False,
                "unbound_cmax_uM": 0.00715,
                "source": "PMC5511563",
                "notes": "",
            },
        ]
    ).to_csv(ref_path, index=False)

    pk_index = load_pk_reference(ref_path)
    drugs = pd.DataFrame(
        [
            {"drug_name": "MELPHALAN", "sec_ic50_sarcoma_median_uM": 0.91},
            {"drug_name": "TALAZOPARIB", "sec_ic50_sarcoma_median_uM": 0.022},
            {"drug_name": "OLAPARIB", "sec_ic50_sarcoma_median_uM": 10.0},      # right-censored >10 uM!
            {"drug_name": "ELTROMBOPAG", "sec_ic50_sarcoma_median_uM": 1.8},    # PPB >99% upper bound
            {"drug_name": "CURCUMIN", "sec_ic50_sarcoma_median_uM": 1.38},      # Unlikely
            {"drug_name": "NIFUROXAZIDE", "sec_ic50_sarcoma_median_uM": np.nan},# GI-restricted
            {"drug_name": "VOSAROXIN", "sec_ic50_sarcoma_median_uM": 0.45},     # Synonym match
            {"drug_name": "SN-38", "sec_ic50_sarcoma_median_uM": 0.00061},      # Left-censored
            {"drug_name": "MYSTERYDRUG", "sec_ic50_sarcoma_median_uM": 0.5},    # Unmatched
        ]
    )

    out1 = enrich_drugs_with_pk(drugs, pk_index, cfg)
    out2 = enrich_drugs_with_pk(out1, pk_index, cfg)
    assert list(out1.columns) == list(out2.columns)
    assert out1.equals(out2)

    by_d = {r["drug_name"]: r for _, r in out1.iterrows()}
    assert by_d["MELPHALAN"]["pk_feasibility_tier"] == "Reachable (>=1x)"
    assert by_d["TALAZOPARIB"]["pk_feasibility_tier"] == "Borderline (0.25-1x)"
    assert by_d["OLAPARIB"]["pk_feasibility_tier"] == "Inactive in Secondary (>10 uM)"
    assert by_d["OLAPARIB"]["pk_ic50_bound_type"] == "right_censored_upper_bound"
    assert by_d["ELTROMBOPAG"]["pk_feasibility_tier"] == "Unlikely (<0.25x)"
    assert by_d["ELTROMBOPAG"]["pk_ic50_bound_type"] == "fu_upper_bound"
    assert by_d["CURCUMIN"]["pk_feasibility_tier"] == "Unlikely (<0.25x)"
    assert by_d["NIFUROXAZIDE"]["pk_feasibility_tier"] == "Unlikely (Non-systemic/GI)"
    assert by_d["VOSAROXIN"]["pk_feasibility_tier"] == "Reachable (>=1x)"
    assert by_d["SN-38"]["pk_ic50_bound_type"] == "left_censored_lower_bound"
    assert by_d["SN-38"]["pk_feasibility_tier"] == "Reachable (>=1x)"
    assert by_d["MYSTERYDRUG"]["pk_feasibility_tier"] == "Unmatched"


def test_run_analyze_pk_skips_safely_when_unconfigured(tmp_path: Path) -> None:
    cfg = build_test_config()
    out = run_analyze_pk(cfg, tmp_path)
    assert out == {}
    assert not (tmp_path / "data" / "processed" / "pk_audit.json").exists()


def test_pmc_typo_fixes_and_venetoclax_override(tmp_path: Path) -> None:
    xml = b"""
    <article>
      <body>
        <table-wrap id="T1">
          <table>
            <tr><th>Generic</th><th>Brand</th><th>Dose</th><th>Unit</th><th>Route</th><th>inf</th><th>Cmax(uM)</th><th>Cmax(ng)</th><th>AUC</th><th>Tmax</th><th>T1/2</th><th>PPB</th></tr>
            <tr><td>Thiolguanine</td><td>Tabloid</td><td>2</td><td>mg/kg</td><td>PO</td><td>-</td><td>0.313</td><td>52</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
            <tr><td>Gemcitabine</td><td>Gemzar</td><td>1250</td><td>mg/m2</td><td>IV</td><td>iO min</td><td>89.3</td><td>23500</td><td>-</td><td>-</td><td>-</td><td>negligible</td></tr>
            <tr><td>Venetoclax</td><td>Venclexta</td><td>400</td><td>mg</td><td>PO</td><td>-</td><td>4.48</td><td>21000</td><td>-</td><td>-</td><td>-</td><td>&gt;99%</td></tr>
          </table>
        </table-wrap>
      </body>
    </article>
    """
    out_csv = tmp_path / "clinical_pk_cmax.csv"
    meta = build_pk_reference_table(out_csv, xml_bytes=xml)
    df = pd.read_csv(out_csv)

    # No duplicate thiolguanine/thioguanine row; PMC primary numeric PK preserved with merged notes.
    tg_rows = df[df["drug_name"].str.lower().str.contains("thioguan|thiolguan")]
    assert len(tg_rows) == 1
    assert tg_rows.iloc[0]["total_cmax_uM"] == pytest.approx(0.313)
    assert "6-tg" in str(tg_rows.iloc[0]["synonyms"]).lower()

    # Gemcitabine OCR typo fixed.
    gem = df[df["drug_name"].str.lower() == "gemcitabine"].iloc[0]
    assert gem["dose_regimen"] == "1250 mg/m2 (10 min)"

    # Venetoclax overridden with FDA label (2100 ng/mL / 868.44 = 2.418 uM).
    ven = df[df["drug_name"].str.lower() == "venetoclax"].iloc[0]
    assert ven["total_cmax_uM"] == pytest.approx(2100.0 / 868.44, abs=1e-3)
    assert "FDA Venclexta" in ven["source"]
    assert meta["implied_mw_warnings"] == []


def test_right_censored_inactive_takes_priority_over_missing_unbound() -> None:
    cfg = build_test_config()
    pk_index = {
        "thioguanine": {
            "drug_name": "Thioguanine",
            "dose_regimen": "2 mg/kg",
            "route": "PO",
            "total_cmax_uM": 0.313,
            "ppb_raw": "-",
            "fu_est": np.nan,
            "is_fu_upper_bound": False,
            "unbound_cmax_uM": np.nan,
            "source": "PMC5511563",
            "notes": "",
        }
    }
    drugs = pd.DataFrame([{"drug_name": "THIOGUANINE", "sec_ic50_sarcoma_median_uM": 10.0}])
    out = enrich_drugs_with_pk(drugs, pk_index, cfg)
    assert out.iloc[0]["pk_feasibility_tier"] == "Inactive in Secondary (>10 uM)"
    assert out.iloc[0]["pk_ic50_bound_type"] == "right_censored_upper_bound"


def test_fmt_cmax_ratio_scientific_and_lonsurf_display() -> None:
    assert _fmt_cmax_ratio(0.000098, "fu_upper_bound") == "<=9.8e-05x"
    assert _fmt_pk_tier_display("Reachable (Upper Bound)", "[Lonsurf配合前提・単剤不可] test") == (
        "Reachable (Upper Bound; 要Lonsurf配合)"
    )
