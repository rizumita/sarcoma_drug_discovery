"""Build data/reference/pmda_approved.csv from KEGG DRUG REST API (academic use).

Strict JP approval rule:
  A KEGG DRUG entry is marked `pmda_approved = True` ONLY when its `REMARK`
  `Product` line contains a `<JP>` or `<JP/...>` regulatory tag (e.g. `<JP/US>`).
  Having `(JAN)` in the NAME field alone is NOT treated as marketed approval.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests

from sarcoma_drug_discovery.config import PipelineConfig, load_config
from sarcoma_drug_discovery.preprocess import canonicalize_match_name, normalize_drug_name

logger = logging.getLogger(__name__)

KEGG_LIST_DRUG_URL = "https://rest.kegg.jp/list/drug"
KEGG_GET_URL = "https://rest.kegg.jp/get"

_JP_PRODUCT_RE = re.compile(r"<(?:[^>]*/)?JP(?:/[^>]*)?>", flags=re.IGNORECASE)
_DS_TAG_RE = re.compile(r"\s*\[DS:[^\]]+\]")
_PAREN_TAG_RE = re.compile(r"\s*\([^)]*\)")
_THERA_CAT_RE = re.compile(r"Therapeutic category:\s*(.+)", flags=re.IGNORECASE)
_ATC_RE = re.compile(r"ATC code:\s*(.+)", flags=re.IGNORECASE)

_ONCOLOGY_KEYWORDS = (
    "antineoplastic",
    "cancer",
    "carcinoma",
    "sarcoma",
    "leukemia",
    "lymphoma",
    "melanoma",
    "myeloma",
    "myelofibrosis",
    "tumor",
    "tumour",
    "glioma",
    "neoplasm",
    "mesothelioma",
    "neuroblastoma",
)

_TARGET_PHASES = frozenset(
    {
        "launched",
        "approved",
        "phase 4",
        "phase 3",
        "phase 2/phase 3",
        "phase 2",
        "phase 1/phase 2",
        "",
    }
)


def _split_kegg_sections(entry_text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in entry_text.splitlines():
        if len(line) >= 12 and line[:12].strip():
            current = line[:12].strip().upper()
            sections.setdefault(current, []).append(line[12:].strip())
        elif current and line.strip():
            sections.setdefault(current, []).append(line.strip())
    return sections


def parse_kegg_drug_entry(entry_text: str) -> dict[str, Any]:
    """Parse one KEGG DRUG flatfile entry into PMDA reference attributes."""
    sections = _split_kegg_sections(entry_text)
    entry_lines = sections.get("ENTRY", [])
    kegg_id = entry_lines[0].split()[0].strip() if entry_lines and entry_lines[0].split() else ""

    remark_lines = sections.get("REMARK", [])
    efficacy_lines = sections.get("EFFICACY", [])
    # DISEASE can appear as an indented sub-block under EFFICACY or standalone.
    disease_lines: list[str] = list(sections.get("DISEASE", []))
    clean_efficacy_lines: list[str] = []
    in_disease_sub = False
    for line in efficacy_lines:
        if line.startswith("DISEASE"):
            in_disease_sub = True
            rest = line[len("DISEASE") :].strip()
            if rest:
                disease_lines.append(rest)
        elif in_disease_sub:
            disease_lines.append(line)
        else:
            clean_efficacy_lines.append(line)

    # Strict JP product tag check in REMARK Product lines only.
    product_lines = [l for l in remark_lines if l.lower().startswith("product")]
    pmda_approved = any(_JP_PRODUCT_RE.search(l) for l in product_lines)

    # Therapeutic category & ATC code extraction.
    thera_codes: list[str] = []
    atc_codes: list[str] = []
    for l in remark_lines:
        m_th = _THERA_CAT_RE.search(l)
        if m_th:
            thera_codes.extend(tok.strip() for tok in m_th.group(1).split() if tok.strip())
        m_atc = _ATC_RE.search(l)
        if m_atc:
            atc_codes.extend(tok.strip().upper() for tok in m_atc.group(1).split() if tok.strip())

    # Clean DISEASE names (strip [DS:...]) and preserve order/uniqueness.
    cleaned_diseases: list[str] = []
    seen_dis: set[str] = set()
    for dl in disease_lines:
        cleaned = _DS_TAG_RE.sub("", dl).strip()
        if cleaned and cleaned.lower() not in seen_dis:
            seen_dis.add(cleaned.lower())
            cleaned_diseases.append(cleaned)

    efficacy_text = " ".join(clean_efficacy_lines).strip()
    indications = ", ".join(cleaned_diseases) if cleaned_diseases else efficacy_text

    # Oncology detection: JSCC/Japan therapeutic category 42xx, ATC L01*, or text keywords.
    combined_low = " ".join([efficacy_text, " ".join(cleaned_diseases)]).lower()
    is_oncology = (
        any(code.startswith("42") for code in thera_codes)
        or any(code.startswith("L01") for code in atc_codes)
        or any(kw in combined_low for kw in _ONCOLOGY_KEYWORDS)
    )
    # Exclude Kaposi's sarcoma and antifolate antidotes (e.g. leucovorin) from sarcoma-standard flag.
    is_antidote = "antidote" in efficacy_text.lower()
    is_sarcoma_approved = (
        is_oncology
        and (not is_antidote)
        and any(
            ("sarcoma" in d.lower()) and ("kaposi" not in d.lower())
            for d in cleaned_diseases
        )
    )

    # Non-systemic / diagnostic route detection from therapeutic category & efficacy.
    route = ""
    if any(code.startswith("43") for code in thera_codes) or "diagnostic" in efficacy_text.lower():
        route = "diagnostic"
    elif any(code.startswith("131") for code in thera_codes):
        route = "ophthalmic"
    elif any(code.startswith("27") for code in thera_codes):
        route = "dental"
    elif any(code.startswith("26") for code in thera_codes):
        route = "topical"

    return {
        "kegg_id": kegg_id,
        "pmda_approved": pmda_approved,
        "diseases": cleaned_diseases,
        "efficacy": efficacy_text,
        "approved_indications": indications,
        "is_oncology": is_oncology,
        "is_sarcoma_approved": is_sarcoma_approved,
        "route": route,
    }


def _index_kegg_drug_list(list_text: str) -> dict[str, set[str]]:
    name_to_ids: dict[str, set[str]] = {}
    for line in list_text.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        did, names_raw = parts
        did = did.strip()
        if not did:
            continue
        for raw_name in names_raw.split(";"):
            base = _PAREN_TAG_RE.sub("", raw_name).strip()
            canon = canonicalize_match_name(base)
            if canon:
                name_to_ids.setdefault(canon, set()).add(did)
    return name_to_ids


def _get_with_retry(
    session: Any,
    url: str,
    *,
    timeout: float = 30.0,
    max_retries: int = 2,
    sleep_fn: Any = time.sleep,
) -> str:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            return str(resp.text)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep_fn(1.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def build_pmda_reference_table(
    config: PipelineConfig,
    base_dir: Path,
    *,
    sleep_seconds: float = 0.35,
    batch_size: int = 10,
    session: Any = None,
    sleep_fn: Any = time.sleep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build data/reference/pmda_approved.csv from KEGG DRUG REST API (academic use)."""
    proc_meta_path = base_dir / "data" / "processed" / "prism_meta.csv"
    if not proc_meta_path.exists():
        raise FileNotFoundError(
            f"Processed PRISM metadata not found: {proc_meta_path}. Run preprocess first."
        )

    prism_meta = pd.read_csv(proc_meta_path, low_memory=False)
    phase_low = prism_meta["clinical_phase_raw"].fillna("").astype(str).str.strip().str.lower()
    known_sarcoma_norms = {
        normalize_drug_name(d) for d in config.positive_controls.known_sarcoma_drugs if d
    }

    name_norms = prism_meta["drug_name_norm"].fillna("").astype(str).str.strip()
    in_pool = phase_low.isin(_TARGET_PHASES) | name_norms.isin(known_sarcoma_norms)
    pool_df = prism_meta[in_pool & (name_norms != "")].copy()

    # Map normalized drug name -> first non-empty InChIKey and synonym candidates.
    name_to_inchikey: dict[str, str] = {}
    name_to_synonyms: dict[str, list[str]] = {}
    for _, row in pool_df.iterrows():
        nm = str(row["drug_name_norm"]).strip()
        ik = str(row.get("inchikey", "") or "").strip()
        if ik.lower() == "nan":
            ik = ""
        if nm not in name_to_inchikey or (not name_to_inchikey[nm] and ik):
            name_to_inchikey[nm] = ik
        syns_raw = str(row.get("synonyms", "") or "").strip()
        if syns_raw and syns_raw.lower() != "nan":
            syn_list = name_to_synonyms.setdefault(nm, [])
            for tok in re.split(r"[,;|]", syns_raw):
                t = tok.strip()
                if t and t not in syn_list:
                    syn_list.append(t)

    owned_session: requests.Session | None = None
    active_session = session
    if active_session is None:
        owned_session = requests.Session()
        active_session = owned_session

    try:
        logger.info("Fetching KEGG DRUG name index from %s", KEGG_LIST_DRUG_URL)
        list_text = _get_with_retry(active_session, KEGG_LIST_DRUG_URL, sleep_fn=sleep_fn)
        kegg_index = _index_kegg_drug_list(list_text)

        name_to_dids: dict[str, list[str]] = {}
        unique_dids: set[str] = set()
        n_matched_via_synonym = 0
        for nm in sorted(name_to_inchikey.keys()):
            canon_primary = canonicalize_match_name(nm)
            dids_set: set[str] = set(kegg_index.get(canon_primary, set()))
            if not dids_set:
                for syn in name_to_synonyms.get(nm, []):
                    canon_syn = canonicalize_match_name(syn)
                    if canon_syn and canon_syn in kegg_index:
                        dids_set.update(kegg_index[canon_syn])
                        n_matched_via_synonym += 1
                        break
            if dids_set:
                name_to_dids[nm] = sorted(dids_set)
                unique_dids.update(dids_set)

        sorted_dids = sorted(unique_dids)
        batches = [
            sorted_dids[i : i + batch_size] for i in range(0, len(sorted_dids), batch_size)
        ]
        logger.info(
            "Pool=%d drugs, matched=%d drugs (%d unique KEGG D-IDs in %d batches).",
            len(name_to_inchikey),
            len(name_to_dids),
            len(sorted_dids),
            len(batches),
        )

        parsed_by_id: dict[str, dict[str, Any]] = {}
        failed_batches = 0
        for b_idx, batch in enumerate(batches, start=1):
            url = f"{KEGG_GET_URL}/{'+'.join(batch)}"
            try:
                text = _get_with_retry(active_session, url, sleep_fn=sleep_fn)
                for chunk in text.split("///"):
                    if not chunk.strip():
                        continue
                    parsed = parse_kegg_drug_entry(chunk)
                    if parsed["kegg_id"]:
                        parsed_by_id[parsed["kegg_id"]] = parsed
            except Exception as exc:
                failed_batches += 1
                logger.warning("KEGG batch %d/%d failed: %s", b_idx, len(batches), exc)

            if sleep_seconds > 0 and b_idx < len(batches):
                sleep_fn(sleep_seconds)
            if b_idx % 50 == 0 or b_idx == len(batches):
                logger.info("KEGG progress: %d/%d batches (%d entries parsed)", b_idx, len(batches), len(parsed_by_id))
    finally:
        if owned_session is not None:
            owned_session.close()

    records: list[dict[str, Any]] = []
    for nm in sorted(name_to_dids.keys()):
        entries = [parsed_by_id[d] for d in name_to_dids[nm] if d in parsed_by_id]
        if not entries:
            continue

        pmda_approved = any(e["pmda_approved"] for e in entries)
        is_oncology = any(e["is_oncology"] for e in entries)
        is_sarcoma_approved = any(e["is_sarcoma_approved"] for e in entries)

        # Prefer JP-approved entries when aggregating indications and route.
        jp_entries = [e for e in entries if e["pmda_approved"]]
        ind_source = jp_entries if jp_entries else entries

        # Collect DISEASE labels strictly first; only fall back to EFFICACY if NO entry has DISEASE.
        disease_seen: set[str] = set()
        disease_parts: list[str] = []
        for e in ind_source:
            for d_item in e.get("diseases", []):
                d_clean = str(d_item).strip()
                if d_clean and d_clean.lower() not in disease_seen:
                    disease_seen.add(d_clean.lower())
                    disease_parts.append(d_clean)

        if disease_parts:
            approved_indications = ", ".join(disease_parts)
        else:
            eff_seen: set[str] = set()
            eff_parts: list[str] = []
            for e in ind_source:
                eff = str(e.get("efficacy", "")).strip()
                if eff and eff.lower() not in eff_seen:
                    eff_seen.add(eff.lower())
                    eff_parts.append(eff)
            approved_indications = ", ".join(eff_parts)

        routes = [str(e["route"]).strip() for e in ind_source]
        # Only mark non-systemic if EVERY relevant formulation is non-systemic.
        agg_route = routes[0] if (routes and all(r for r in routes)) else ""

        records.append(
            {
                "drug_name": nm,
                "inchikey": name_to_inchikey.get(nm, ""),
                "pmda_approved": pmda_approved,
                "approved_indications": approved_indications,
                "is_oncology": is_oncology,
                "is_sarcoma_approved": is_sarcoma_approved,
                "route": agg_route,
                "kegg_ids": ";".join(e["kegg_id"] for e in entries),
            }
        )

    out_df = pd.DataFrame(
        records,
        columns=[
            "drug_name",
            "inchikey",
            "pmda_approved",
            "approved_indications",
            "is_oncology",
            "is_sarcoma_approved",
            "route",
            "kegg_ids",
        ],
    )

    ref_rel = config.approval.reference_csv or "data/reference/pmda_approved.csv"
    ref_path = base_dir / ref_rel
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(ref_path, index=False)

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "KEGG DRUG REST API (academic / non-commercial use only)",
        "jp_approval_rule": "REMARK Product line contains <JP> or <JP/...> tag",
        "pool_drugs": len(name_to_inchikey),
        "matched_drugs": len(name_to_dids),
        "matched_via_synonym": n_matched_via_synonym,
        "output_rows": int(len(out_df)),
        "pmda_approved_count": int(out_df["pmda_approved"].sum()) if not out_df.empty else 0,
        "oncology_count": int(out_df["is_oncology"].sum()) if not out_df.empty else 0,
        "sarcoma_approved_count": int(out_df["is_sarcoma_approved"].sum()) if not out_df.empty else 0,
        "unique_kegg_ids_requested": len(sorted_dids),
        "kegg_entries_parsed": len(parsed_by_id),
        "failed_batches": failed_batches,
        "output_path": str(ref_path),
    }
    meta_path = ref_path.parent / "pmda_reference_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Saved PMDA reference: %s (%d rows, %d JP-approved)", ref_path, len(out_df), metadata["pmda_approved_count"])
    return out_df, metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sarcoma-build-pmda-ref",
        description="Build data/reference/pmda_approved.csv from KEGG DRUG REST API (academic use).",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    parser.add_argument("--base-dir", default=".", help="Project base directory.")
    parser.add_argument("--sleep", type=float, default=0.35, help="Sleep seconds between KEGG batch requests (<=3 req/s).")
    parser.add_argument("--batch-size", type=int, default=10, help="KEGG D-IDs per batch get request (max 10).")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    build_pmda_reference_table(
        cfg,
        Path(args.base_dir).resolve(),
        sleep_seconds=args.sleep,
        batch_size=min(max(args.batch_size, 1), 10),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
