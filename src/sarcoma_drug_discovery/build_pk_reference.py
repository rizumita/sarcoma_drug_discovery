"""Build clinical PK (total/unbound Cmax) reference table from PMC5511563 + FDA-label supplement."""

from __future__ import annotations

import argparse
import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests

from sarcoma_drug_discovery.config import load_config
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import canonicalize_match_name

logger = logging.getLogger(__name__)

PMC_ID = "PMC5511563"
PMC_XML_URL = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={PMC_ID}&retmode=xml"

_NUM_PATTERN = re.compile(r"\d+(?:\.\d+)?")
_PMC_NAME_FIXES: dict[str, str] = {
    "thiolguanine": "Thioguanine",
}
_OCR_IO_MIN_PATTERN = re.compile(r"\biO\b")

_REF_COLUMNS = [
    "drug_name",
    "synonyms",
    "brand_name",
    "dose_regimen",
    "route",
    "total_cmax_uM",
    "total_cmax_ng_mL",
    "ppb_raw",
    "fu_est",
    "fu_min",
    "fu_max",
    "is_fu_upper_bound",
    "unbound_cmax_uM",
    "t_half_hr",
    "source",
    "notes",
]

# Post-2017 / sarcoma-priority drugs absent from Liston & Davis 2017 (PMC5511563).
# total_cmax_uM is derived as cmax_ng_mL / mw_g_mol when cmax_ng_mL and mw_g_mol are provided.
CURATED_PK_SUPPLEMENT: list[dict[str, Any]] = [
    {
        "drug_name": "talazoparib",
        "synonyms": "bmn-673",
        "brand_name": "Talzenna",
        "dose_regimen": "1 mg QD (ss)",
        "route": "PO",
        "cmax_ng_mL": 16.4,
        "mw_g_mol": 380.35,
        "ppb_raw": "74%",
        "t_half_hr": "90",
        "source": "FDA Talzenna prescribing information",
        "notes": "Steady-state geometric mean Cmax at 1 mg QD",
    },
    {
        "drug_name": "niraparib",
        "synonyms": "mk-4827",
        "brand_name": "Zejula",
        "dose_regimen": "300 mg QD (ss)",
        "route": "PO",
        "cmax_ng_mL": 1280.0,
        "mw_g_mol": 320.39,
        "ppb_raw": "83%",
        "t_half_hr": "36",
        "source": "FDA Zejula NDA 208447 Clinical Pharmacology Review",
        "notes": "Steady-state mean Cmax (single dose ~804 ng/mL)",
    },
    {
        "drug_name": "trilaciclib",
        "synonyms": "g1t28",
        "brand_name": "Cosela",
        "dose_regimen": "240 mg/m2 (30 min)",
        "route": "IV",
        "cmax_ng_mL": 1410.0,
        "mw_g_mol": 446.55,
        "ppb_raw": "69%",
        "t_half_hr": "14",
        "source": "FDA Cosela prescribing information",
        "notes": "Midpoint of population PK predicted mean Cmax (F 1430 / M 1390 ng/mL)",
    },
    {
        "drug_name": "trifluridine",
        "synonyms": "tas-102|ftd",
        "brand_name": "Lonsurf",
        "dose_regimen": "35 mg/m2 BID (Day 1, w/ tipiracil)",
        "route": "PO",
        "cmax_ng_mL": 2381.0,
        "mw_g_mol": 296.20,
        "ppb_raw": ">96%",
        "t_half_hr": "2.1",
        "source": "FDA Lonsurf NDA 207981 Clinical Pharmacology Review",
        "notes": "[Lonsurf配合前提・単剤不可] Requires Lonsurf oral co-formulation with tipiracil (~2x further ss accumulation); trifluridine alone Cmax=138 ng/mL (ophthalmic only)",
    },
    {
        "drug_name": "eltrombopag",
        "synonyms": "sb-497115",
        "brand_name": "Promacta",
        "dose_regimen": "75 mg QD (ss)",
        "route": "PO",
        "cmax_ng_mL": 12700.0,
        "mw_g_mol": 442.47,
        "ppb_raw": ">99%",
        "t_half_hr": "26-35",
        "source": "FDA Promacta prescribing information",
        "notes": "Steady-state geometric mean Cmax in ITP adults; highly protein bound (>99%)",
    },
    {
        "drug_name": "dienogest",
        "synonyms": "",
        "brand_name": "Visanne",
        "dose_regimen": "2 mg single dose",
        "route": "PO",
        "cmax_ng_mL": 41.5,
        "mw_g_mol": 311.42,
        "ppb_raw": "90%",
        "t_half_hr": "9-10",
        "source": "EMA Visanne SmPC",
        "notes": "Midpoint of reported Cmax (37.9-45.2 ng/mL) at 2 mg PO",
    },
    {
        "drug_name": "remdesivir",
        "synonyms": "gs-5734",
        "brand_name": "Veklury",
        "dose_regimen": "200 mg Day 1 (30 min)",
        "route": "IV",
        "cmax_ng_mL": 2230.0,
        "mw_g_mol": 602.58,
        "ppb_raw": "88–93.6%",
        "t_half_hr": "1",
        "source": "FDA Veklury prescribing information",
        "notes": "Short t1/2 (~1 h); rapidly converted to nucleoside metabolite GS-441524",
    },
    {
        "drug_name": "pyrimethamine",
        "synonyms": "",
        "brand_name": "Daraprim",
        "dose_regimen": "50 mg single dose",
        "route": "PO",
        "cmax_ng_mL": 500.0,
        "mw_g_mol": 248.71,
        "ppb_raw": "87%",
        "t_half_hr": "96",
        "source": "FDA Daraprim label / WHO PK",
        "notes": "Representative adult Cmax (300-800 ng/mL) after 50 mg PO",
    },
    {
        "drug_name": "naloxone",
        "synonyms": "",
        "brand_name": "Narcan",
        "dose_regimen": "4 mg nasal spray",
        "route": "IN",
        "cmax_ng_mL": 4.8,
        "mw_g_mol": 327.37,
        "ppb_raw": "45%",
        "t_half_hr": "2",
        "source": "FDA Narcan prescribing information",
        "notes": "Representative nasal spray peak; IM/IV 0.4 mg Cmax is ~1-2 ng/mL",
    },
    {
        "drug_name": "ciclopirox",
        "synonyms": "ciclopirox olamine|cpx",
        "brand_name": "Loprox",
        "dose_regimen": "80 mg/m2 QD (Phase 1 oral)",
        "route": "PO",
        "cmax_ng_mL": 220.0,
        "mw_g_mol": 207.27,
        "ppb_raw": "96–99%",
        "t_half_hr": "2-3",
        "source": "Minden et al. Am J Hematol 2014 (Phase 1 oral)",
        "notes": "FDA-approved topical only; rapid glucuronidation",
    },
    {
        "drug_name": "curcumin",
        "synonyms": "",
        "brand_name": "",
        "dose_regimen": "Oral standard extract (parent)",
        "route": "PO",
        "cmax_ng_mL": 1.0,
        "mw_g_mol": 368.38,
        "ppb_raw": ">95%",
        "t_half_hr": "-",
        "source": "Human oral PK reviews (unconjugated curcumin <1 ng/mL)",
        "notes": "Very poor oral bioavailability; rapid sulfation/glucuronidation",
    },
    {
        "drug_name": "voreloxin",
        "synonyms": "vosaroxin|sns-595",
        "brand_name": "",
        "dose_regimen": "90 mg/m2 (5-10 min)",
        "route": "IV",
        "cmax_ng_mL": 3700.0,
        "mw_g_mol": 401.44,
        "ppb_raw": "94.5%",
        "t_half_hr": "24-25",
        "source": "Clinical Phase 1/2 PK (90 mg/m2 IV)",
        "notes": "Midpoint of Phase 1/2 peak (~3,300-4,150 ng/mL); investigational",
    },
    {
        "drug_name": "nifuroxazide",
        "synonyms": "",
        "brand_name": "Ercefuryl",
        "dose_regimen": "Oral (GI-restricted)",
        "route": "PO",
        "cmax_ng_mL": None,
        "mw_g_mol": None,
        "ppb_raw": "-",
        "t_half_hr": "-",
        "source": "Clinical pharmacology (GI-restricted oral antibacterial)",
        "notes": "GI-restricted oral antibacterial; negligible systemic absorption in humans",
    },
    {
        "drug_name": "thioguanine",
        "synonyms": "6-thioguanine|6-tg",
        "brand_name": "Tabloid",
        "dose_regimen": "Oral antimetabolite",
        "route": "PO",
        "total_cmax_uM": 0.50,
        "cmax_ng_mL": None,
        "mw_g_mol": None,
        "ppb_raw": "-",
        "t_half_hr": "1.5",
        "source": "Clinical PK literature (parent 6-TG)",
        "notes": "Active intracellular 6-TGN nucleotides drive efficacy; parent plasma t1/2 ~1.5 h",
    },
    {
        "drug_name": "venetoclax",
        "synonyms": "abt-199|gdc-0199",
        "brand_name": "Venclexta",
        "dose_regimen": "400 mg QD (ss, low-fat meal)",
        "route": "PO",
        "cmax_ng_mL": 2100.0,
        "mw_g_mol": 868.44,
        "ppb_raw": ">99%",
        "t_half_hr": "26",
        "source": "FDA Venclexta prescribing information",
        "notes": "Overrides PMC5511563 decimal typo (21000 ng/mL -> 2100 ng/mL); fu < 0.01",
        "override_pmc": True,
    },
]


def parse_protein_binding(raw: str | None) -> tuple[float, float, float, bool]:
    """Parse human plasma protein binding string into (fu_est, fu_min, fu_max, is_fu_upper_bound)."""
    if raw is None:
        return (np.nan, np.nan, np.nan, False)
    text = str(raw).strip()
    low = text.lower()
    if not text or low in {"-", "—", "n/a", "n/a*", "na", "extensive", "nd", "n.d."}:
        return (np.nan, np.nan, np.nan, False)
    if "negligible" in low:
        return (1.0, 1.0, 1.0, False)

    nums = [float(x) for x in _NUM_PATTERN.findall(text)]
    if not nums:
        return (np.nan, np.nan, np.nan, False)

    if text.lstrip().startswith(">"):
        bound_min = min(max(nums[0], 0.0), 100.0)
        fu_upper = max(0.0, 1.0 - bound_min / 100.0)
        return (fu_upper, 0.0, fu_upper, True)

    if text.lstrip().startswith("<"):
        bound_max = min(max(nums[0], 0.0), 100.0)
        fu_lo = max(0.0, 1.0 - bound_max / 100.0)
        fu_est = (fu_lo + 1.0) / 2.0
        return (fu_est, fu_lo, 1.0, False)

    if len(nums) >= 2:
        b_lo = min(max(min(nums), 0.0), 100.0)
        b_hi = min(max(max(nums), 0.0), 100.0)
        fu_min = max(0.0, 1.0 - b_hi / 100.0)
        fu_max = min(1.0, 1.0 - b_lo / 100.0)
        fu_est = (fu_min + fu_max) / 2.0
        return (fu_est, fu_min, fu_max, False)

    bound = min(max(nums[0], 0.0), 100.0)
    fu = max(0.0, min(1.0, 1.0 - bound / 100.0))
    return (fu, fu, fu, False)


def _clean_float(raw: str | None) -> float:
    if raw is None:
        return np.nan
    s = str(raw).strip().replace(",", "")
    if not s or s.lower() in {"-", "bloq", "n.d.", "nd", "na", "n/a"}:
        return np.nan
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def parse_liston_davis_xml(xml_bytes: bytes) -> list[dict[str, Any]]:
    """Parse Tables T1, T2, and T4 from Liston & Davis 2017 PMC XML (PMC5511563)."""
    root = ET.fromstring(xml_bytes)
    raw_rows: list[dict[str, Any]] = []

    for tid in ("T1", "T2", "T4"):
        tw = root.find(f".//table-wrap[@id='{tid}']")
        if tw is None:
            continue
        trs = tw.findall(".//tr")
        for tr in trs[1:]:
            cells = [" ".join("".join(c.itertext()).split()) for c in tr]
            if len(cells) < 12:
                continue
            generic = cells[0].lstrip("* ").strip()
            if not generic:
                continue
            fixed_name = _PMC_NAME_FIXES.get(generic.lower())
            if fixed_name:
                generic = fixed_name
            total_uM = _clean_float(cells[6])
            if not np.isfinite(total_uM) or total_uM <= 0.0:
                continue
            cmax_ng = _clean_float(cells[7])
            ppb_raw = cells[11].strip()
            fu_est, fu_min, fu_max, is_upper = parse_protein_binding(ppb_raw)
            unbound_uM = float(total_uM * fu_est) if np.isfinite(fu_est) else np.nan

            dose_val = cells[2].strip()
            dose_unit = cells[3].strip()
            infusion = _OCR_IO_MIN_PATTERN.sub("10", cells[5].strip())
            dose_parts = [p for p in (dose_val, dose_unit) if p and p != "-"]
            dose_regimen = " ".join(dose_parts)
            if infusion and infusion != "-":
                dose_regimen = f"{dose_regimen} ({infusion})".strip()

            raw_rows.append(
                {
                    "drug_name": generic,
                    "synonyms": "",
                    "brand_name": cells[1].strip(),
                    "dose_regimen": dose_regimen,
                    "route": cells[4].strip(),
                    "total_cmax_uM": float(total_uM),
                    "total_cmax_ng_mL": float(cmax_ng) if np.isfinite(cmax_ng) else np.nan,
                    "ppb_raw": ppb_raw,
                    "fu_est": fu_est,
                    "fu_min": fu_min,
                    "fu_max": fu_max,
                    "is_fu_upper_bound": is_upper,
                    "unbound_cmax_uM": unbound_uM,
                    "t_half_hr": cells[10].strip(),
                    "source": f"Liston & Davis 2017 (Clin Cancer Res; {PMC_ID})",
                    "notes": "Active metabolite" if cells[0].lstrip().startswith("*") else "",
                }
            )

    # Deduplicate deterministically by canonical name: keep highest total_cmax_uM.
    # Liposomal entries keep "(liposomal)" in drug_name so standard formulations are not shadowed.
    dedup: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        key = canonicalize_match_name(row["drug_name"])
        if not key:
            continue
        prev = dedup.get(key)
        if prev is None or float(row["total_cmax_uM"]) > float(prev["total_cmax_uM"]):
            dedup[key] = row

    return [dedup[k] for k in sorted(dedup.keys())]


def _materialize_supplement_row(spec: dict[str, Any]) -> dict[str, Any]:
    total_uM = spec.get("total_cmax_uM")
    cmax_ng = spec.get("cmax_ng_mL")
    mw = spec.get("mw_g_mol")
    if total_uM is None and cmax_ng is not None and mw is not None and float(mw) > 0:
        total_uM = float(cmax_ng) / float(mw)
    total_uM_f = float(total_uM) if total_uM is not None and np.isfinite(float(total_uM)) else np.nan
    cmax_ng_f = float(cmax_ng) if cmax_ng is not None and np.isfinite(float(cmax_ng)) else np.nan

    ppb_raw = str(spec.get("ppb_raw", "-"))
    fu_est, fu_min, fu_max, is_upper = parse_protein_binding(ppb_raw)
    unbound_uM = (
        float(total_uM_f * fu_est)
        if (np.isfinite(total_uM_f) and np.isfinite(fu_est))
        else np.nan
    )
    return {
        "drug_name": str(spec["drug_name"]).strip(),
        "synonyms": str(spec.get("synonyms", "")),
        "brand_name": str(spec.get("brand_name", "")),
        "dose_regimen": str(spec.get("dose_regimen", "")),
        "route": str(spec.get("route", "")),
        "total_cmax_uM": total_uM_f,
        "total_cmax_ng_mL": cmax_ng_f,
        "ppb_raw": ppb_raw,
        "fu_est": fu_est,
        "fu_min": fu_min,
        "fu_max": fu_max,
        "is_fu_upper_bound": is_upper,
        "unbound_cmax_uM": unbound_uM,
        "t_half_hr": str(spec.get("t_half_hr", "-")),
        "source": str(spec.get("source", "")),
        "notes": str(spec.get("notes", "")),
    }


def fetch_pmc_xml(url: str = PMC_XML_URL, *, timeout: float = 30.0) -> bytes:
    """Download PMC XML from NCBI E-utilities."""
    resp = requests.get(
        url,
        headers={"User-Agent": "sarcoma-drug-discovery/0.1"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.content


def build_pk_reference_table(
    out_path: Path,
    *,
    xml_bytes: bytes | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Build and write clinical_pk_cmax.csv and pk_reference_metadata.json."""
    if xml_bytes is None:
        logger.info("Fetching %s from NCBI E-utilities...", PMC_ID)
        xml_bytes = fetch_pmc_xml(timeout=timeout)

    pmc_rows = parse_liston_davis_xml(xml_bytes)
    by_key: dict[str, dict[str, Any]] = {}
    for row in pmc_rows:
        key = canonicalize_match_name(row["drug_name"])
        if key:
            by_key[key] = row

    n_supplement_added = 0
    n_supplement_overridden = 0
    for spec in CURATED_PK_SUPPLEMENT:
        s_row = _materialize_supplement_row(spec)
        key = canonicalize_match_name(s_row["drug_name"])
        if not key:
            continue
        if key not in by_key:
            by_key[key] = s_row
            n_supplement_added += 1
        elif bool(spec.get("override_pmc", False)):
            by_key[key] = s_row
            n_supplement_overridden += 1
        else:
            # Keep PMC5511563 primary numeric PK values; merge missing synonyms and append notes.
            existing = by_key[key]
            ex_syns = {s.strip() for s in str(existing.get("synonyms", "") or "").split("|") if s.strip()}
            new_syns = {s.strip() for s in str(s_row.get("synonyms", "") or "").split("|") if s.strip()}
            if new_syns - ex_syns:
                existing["synonyms"] = "|".join(sorted(ex_syns | new_syns))
            ex_note = str(existing.get("notes", "") or "").strip()
            new_note = str(s_row.get("notes", "") or "").strip()
            if new_note and new_note not in ex_note:
                existing["notes"] = f"{ex_note}; {new_note}".strip("; ")

    ordered_rows = [by_key[k] for k in sorted(by_key.keys())]
    df = pd.DataFrame(ordered_rows, columns=_REF_COLUMNS)

    # Sanity-check implied molecular weight (ng/mL / uM) to catch source unit/decimal typos.
    implied_mw_warnings: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        t_uM = r["total_cmax_uM"]
        t_ng = r["total_cmax_ng_mL"]
        if pd.notna(t_uM) and pd.notna(t_ng) and float(t_uM) > 0:
            imw = float(t_ng) / float(t_uM)
            if imw < 50.0 or imw > 2000.0:
                warn_entry = {
                    "drug_name": str(r["drug_name"]),
                    "total_cmax_uM": float(t_uM),
                    "total_cmax_ng_mL": float(t_ng),
                    "implied_mw": round(imw, 2),
                    "source": str(r["source"]),
                }
                implied_mw_warnings.append(warn_entry)
                logger.warning("Implied MW outlier in PK reference: %s", warn_entry)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    sha = compute_sha256(out_path)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_pmcid": PMC_ID,
        "source_citation": "Liston & Davis, Clin Cancer Res 2017;23(14):3489-3498 (PMC5511563) + curated FDA/clinical PK supplement",
        "output_path": str(out_path),
        "sha256": sha,
        "n_pmc_rows": len(pmc_rows),
        "n_supplement_rows": n_supplement_added,
        "n_supplement_overridden": n_supplement_overridden,
        "output_rows": len(df),
        "n_with_unbound_cmax": int(df["unbound_cmax_uM"].notna().sum()),
        "implied_mw_warnings": implied_mw_warnings,
    }
    meta_path = out_path.parent / "pk_reference_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Built PK reference: %d rows (PMC=%d, supplement=%d, unbound_cmax=%d) -> %s",
        len(df),
        len(pmc_rows),
        n_supplement_added,
        meta["n_with_unbound_cmax"],
        out_path,
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sarcoma-build-pk-ref",
        description="Build clinical PK (total/unbound Cmax) reference CSV from PMC5511563 + FDA labels.",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    parser.add_argument("--base-dir", default=".", help="Project base directory.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    rel = cfg.pk.reference_csv or "data/reference/clinical_pk_cmax.csv"
    out_path = Path(args.base_dir).resolve() / rel
    build_pk_reference_table(out_path, timeout=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
