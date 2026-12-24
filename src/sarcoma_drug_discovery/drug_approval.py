"""Step 4b: FDA / PMDA drug approval verification with caching and safe fallback."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from sarcoma_drug_discovery.config import ApprovalConfig, PipelineConfig
from sarcoma_drug_discovery.preprocess import canonicalize_match_name, normalize_drug_name

logger = logging.getLogger(__name__)

CHEMBL_MOLECULE_URL = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
KEGG_FIND_DRUG_URL = "https://rest.kegg.jp/find/drug"

_ONCOLOGY_KEYWORDS = (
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
    "antineoplastic",
    "oncolog",
    "malignan",
    "mesothelioma",
    "neuroblastoma",
)

CACHE_SCHEMA_VERSION = 2


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    return str(val).strip().lower() in {"true", "1", "yes", "y", "t"}


def normalize_clinical_phase(raw_phase: str | None) -> tuple[str, bool, bool]:
    """Normalize clinical_phase string -> (normalized_phase, is_approved_from_phase, is_withdrawn)."""
    if raw_phase is None or (isinstance(raw_phase, float) and pd.isna(raw_phase)):
        return "Unknown", False, False
    text = str(raw_phase).strip()
    if not text or text.lower() in {"nan", "none", "unknown", "na", "n/a"}:
        return "Unknown", False, False
    low = text.lower()

    # Withdrawn strictly takes precedence and must never be classified as approved.
    if "withdrawn" in low:
        return "Withdrawn", False, True
    if any(k in low for k in ("launched", "approved", "phase 4", "phase iv")):
        return "Approved", True, False
    if "phase 3" in low or "phase iii" in low:
        return "Phase 3", False, False
    if "phase 2" in low or "phase ii" in low:
        return "Phase 2", False, False
    if "phase 1" in low or "phase i" in low:
        return "Phase 1", False, False
    if "preclinical" in low or "discovery" in low:
        return "Preclinical", False, False
    return "Unknown", False, False


def is_non_systemic(
    *,
    route: str = "",
    indication: str = "",
    moa: str = "",
    keywords: list[str] | tuple[str, ...] = (),
) -> bool:
    """Detect topical/ophthalmic/antiseptic/disinfectant non-systemic drugs."""
    combined = " ".join([route or "", indication or "", moa or ""]).lower()
    if not combined.strip():
        return False
    return any(kw.strip().lower() in combined for kw in keywords if kw.strip())


def has_oncology_indication(indication: str, *, is_oncology_flag: bool = False) -> bool:
    """Return True if drug has an oncology indication."""
    if is_oncology_flag:
        return True
    low = (indication or "").lower()
    return any(kw in low for kw in _ONCOLOGY_KEYWORDS)


class ApprovalCache:
    """JSON cache with fetched_at timestamp and TTL enforcement."""

    def __init__(self, path: Path, ttl_days: int = 30) -> None:
        self.path = path
        self.ttl_days = ttl_days
        self._data: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._data = {}
            return
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._data = loaded
        except Exception as exc:
            logger.warning("Failed to read approval cache %s: %s", self.path, exc)
            self._data = {}

    def get(self, key: str, *, now: datetime | None = None) -> dict[str, Any] | None:
        entry = self._data.get(key)
        if not isinstance(entry, dict):
            return None
        if entry.get("schema_v") != CACHE_SCHEMA_VERSION:
            return None
        fetched_raw = entry.get("fetched_at")
        if not fetched_raw:
            return None
        try:
            fetched_dt = datetime.fromisoformat(str(fetched_raw))
            if fetched_dt.tzinfo is None:
                fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
        ref_now = now or datetime.now(timezone.utc)
        if self.ttl_days == 0:
            return None
        if ref_now - fetched_dt > timedelta(days=self.ttl_days):
            return None
        return entry

    def set(self, key: str, payload: dict[str, Any], *, now: datetime | None = None) -> None:
        ref_now = now or datetime.now(timezone.utc)
        record = dict(payload)
        record["schema_v"] = CACHE_SCHEMA_VERSION
        record["fetched_at"] = ref_now.isoformat()
        self._data[key] = record
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        self._dirty = False

    def __len__(self) -> int:
        return len(self._data)


def load_local_reference(path: Path | None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load optional data/reference/pmda_approved.csv into exact-match InChIKey and name dicts."""
    by_inchikey: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    if path is None or not path.exists():
        return by_inchikey, by_name

    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip().lower() for c in df.columns]
    for _, row in df.iterrows():
        rec = {
            "pmda_approved": _parse_bool(row.get("pmda_approved", False)),
            "approved_indications": str(row.get("approved_indications", "") or "").strip(),
            "is_oncology": _parse_bool(row.get("is_oncology", False)),
            "is_sarcoma_approved": _parse_bool(row.get("is_sarcoma_approved", False)),
            "route": str(row.get("route", "") or "").strip(),
        }
        for k in ("approved_indications", "route"):
            if rec[k].lower() == "nan":
                rec[k] = ""

        ik = str(row.get("inchikey", "") or "").strip().upper()
        if ik and ik != "NAN":
            by_inchikey[ik] = rec
        raw_name = str(row.get("drug_name", "") or "")
        name_norm = normalize_drug_name(raw_name)
        if name_norm:
            by_name[name_norm] = rec
        name_canon = canonicalize_match_name(raw_name)
        if name_canon and name_canon not in by_name:
            by_name[name_canon] = rec
    return by_inchikey, by_name


def _extract_chembl_status(molecules: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not molecules:
        return None
    mol = molecules[0]
    withdrawn_flag = bool(mol.get("withdrawn_flag", False))
    max_phase_raw = mol.get("max_phase")
    try:
        max_phase = float(max_phase_raw) if max_phase_raw is not None else 0.0
    except (TypeError, ValueError):
        max_phase = 0.0
    fda_approved = (max_phase >= 4.0) and (not withdrawn_flag)
    therapeutic_flag = mol.get("therapeutic_flag")
    topical = mol.get("topical")
    oral = mol.get("oral")
    parenteral = mol.get("parenteral")
    ind_class = mol.get("indication_class")
    return {
        "source": "chembl",
        "chembl_id": mol.get("molecule_chembl_id", ""),
        "fda_approved": fda_approved,
        "max_phase": max_phase,
        "withdrawn": withdrawn_flag,
        "topical": bool(topical) if topical is not None else None,
        "oral": bool(oral) if oral is not None else None,
        "parenteral": bool(parenteral) if parenteral is not None else None,
        "therapeutic_flag": bool(therapeutic_flag) if therapeutic_flag is not None else None,
        "indication_class": str(ind_class).strip() if ind_class else "",
    }


def _query_chembl_with_status(
    *,
    inchikey: str = "",
    smiles: str = "",
    drug_name_norm: str = "",
    timeout: float = 10.0,
    session: requests.Session | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Query ChEMBL REST API -> (result_or_none, request_succeeded)."""
    http = session or requests
    queries: list[dict[str, str]] = []
    if inchikey:
        queries.append({"molecule_structures__standard_inchi_key__exact": inchikey})
    if smiles:
        queries.append({"molecule_structures__canonical_smiles__exact": smiles})
    if drug_name_norm:
        queries.append({"pref_name__iexact": drug_name_norm})

    if not queries:
        return None, True

    for params in queries:
        try:
            resp = http.get(CHEMBL_MOLECULE_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            molecules = payload.get("molecules", [])
            parsed = _extract_chembl_status(molecules)
            if parsed is not None:
                return parsed, True
        except Exception as exc:
            logger.warning("ChEMBL API lookup failed (%s): %s", params, exc)
            return None, False
    return None, True


def query_chembl_api(
    *,
    inchikey: str = "",
    smiles: str = "",
    drug_name_norm: str = "",
    timeout: float = 10.0,
    session: requests.Session | None = None,
) -> dict[str, Any] | None:
    """Query ChEMBL REST API by InChIKey -> SMILES -> normalized generic name."""
    result, _ = _query_chembl_with_status(
        inchikey=inchikey,
        smiles=smiles,
        drug_name_norm=drug_name_norm,
        timeout=timeout,
        session=session,
    )
    return result


def _query_kegg_with_status(
    *,
    drug_name_norm: str,
    timeout: float = 10.0,
    session: requests.Session | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Optional KEGG DRUG lookup -> (result_or_none, request_succeeded)."""
    if not drug_name_norm:
        return None, True
    http = session or requests
    try:
        url = f"{KEGG_FIND_DRUG_URL}/{requests.utils.quote(drug_name_norm)}"
        resp = http.get(url, timeout=timeout)
        resp.raise_for_status()
        text = resp.text.strip()
        if not text:
            return None, True
        # Check exact match in semicolon-separated synonym list on KEGG response lines.
        for line in text.splitlines():
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            kegg_id, names_raw = parts
            synonyms = [normalize_drug_name(n) for n in names_raw.split(";")]
            if drug_name_norm in synonyms:
                return {
                    "source": "kegg",
                    "kegg_id": kegg_id.strip(),
                    "pmda_approved": True,
                }, True
        return None, True
    except Exception as exc:
        logger.warning("KEGG API lookup failed for %r: %s", drug_name_norm, exc)
        return None, False


def query_kegg_api(
    *,
    drug_name_norm: str,
    timeout: float = 10.0,
    session: requests.Session | None = None,
) -> dict[str, Any] | None:
    """Optional KEGG DRUG lookup (academic/non-commercial use only)."""
    result, _ = _query_kegg_with_status(
        drug_name_norm=drug_name_norm,
        timeout=timeout,
        session=session,
    )
    return result


def _make_cache_key(inchikey: str, smiles: str, drug_name_norm: str) -> str:
    if inchikey:
        return f"inchikey:{inchikey.upper()}"
    if smiles:
        return f"smiles:{smiles}"
    return f"name:{drug_name_norm}"


def _classify_repurposing_status(
    *,
    is_approved: bool,
    is_known_sarcoma_drug: bool,
    pmda_status: str,
    fda_status: str,
) -> str:
    if not is_approved:
        return "not_approved"
    if is_known_sarcoma_drug:
        return "known_sarcoma_standard"
    if pmda_status == "approved":
        return "jp_approved_offlabel"
    if fda_status == "approved":
        if pmda_status == "not_approved":
            return "fda_approved_jp_unapproved"
        return "fda_approved_jp_unchecked"
    return "approved_other_or_unknown"


def enrich_drug_approval(
    df: pd.DataFrame,
    config: PipelineConfig,
    base_dir: Path,
    *,
    session: requests.Session | None = None,
    sleep_fn: Any = time.sleep,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Enrich drug statistics dataframe with normalized phase, FDA/PMDA approval, and flags."""
    if df.empty:
        out = df.copy()
        for col, default in [
            ("clinical_phase_norm", "Unknown"),
            ("is_withdrawn", False),
            ("is_approved_from_phase", False),
            ("fda_approved", False),
            ("pmda_approved", False),
            ("fda_status", "unchecked"),
            ("pmda_status", "unchecked"),
            ("is_approved", False),
            ("approved_indications", ""),
            ("is_oncology", False),
            ("is_known_sarcoma_drug", False),
            ("is_topical_or_non_systemic", False),
            ("approval_source", "clinical_phase"),
            ("clinical_repurposing_status", "not_approved"),
        ]:
            out[col] = pd.Series(dtype=type(default))
        return out, {"n_api_looked_up": 0, "n_cache_hits": 0, "n_promoted_approved": 0}

    a_cfg: ApprovalConfig = config.approval
    ref_path = (base_dir / a_cfg.reference_csv) if a_cfg.reference_csv else None
    ref_by_ik, ref_by_name = load_local_reference(ref_path)

    cache_path = base_dir / a_cfg.cache_path
    cache = ApprovalCache(cache_path, ttl_days=a_cfg.cache_ttl_days)

    known_sarcoma_set = {
        normalize_drug_name(d) for d in config.positive_controls.known_sarcoma_drugs if d
    }

    n_api_looked_up = 0
    n_cache_hits = 0
    n_promoted_approved = 0

    owned_session: requests.Session | None = None
    active_session: Any = session
    if active_session is None and (a_cfg.enable_chembl_api or a_cfg.enable_kegg_api):
        owned_session = requests.Session()
        active_session = owned_session

    try:
        rows_out: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            phase_raw = str(row.get("clinical_phase_raw", "") or "")
            phase_norm, is_app_phase, is_withdrawn = normalize_clinical_phase(phase_raw)

            inchikey = str(row.get("inchikey", "") or "").strip().upper()
            if inchikey == "NAN":
                inchikey = ""
            smiles = str(row.get("smiles", "") or "").strip()
            if smiles.lower() == "nan":
                smiles = ""
            drug_name = str(row.get("drug_name", "") or "").strip()
            drug_name_norm = str(row.get("drug_name_norm", "") or "").strip() or normalize_drug_name(
                drug_name
            )
            indication = str(row.get("indication", "") or "").strip()
            if indication.lower() == "nan":
                indication = ""
            moa = str(row.get("moa", "") or "").strip()
            if moa.lower() == "nan":
                moa = ""
            route = str(row.get("route", "") or "").strip()
            if route.lower() == "nan":
                route = ""

            sources: list[str] = ["clinical_phase"]
            fda_approved = False
            pmda_approved = False
            fda_status = "unchecked"
            # Missing rows in pmda_approved.csv stay "unchecked" rather than assuming not_approved.
            pmda_status = "unchecked"
            is_oncology_ref = False
            is_sarcoma_ref = False
            approved_indications = indication
            chembl_non_systemic = False
            chembl_indication_class = ""

            # 1. Local PMDA reference (always checked first: InChIKey -> norm name -> canon name).
            ref_hit = ref_by_ik.get(inchikey) if inchikey else None
            if ref_hit is None and drug_name_norm:
                ref_hit = ref_by_name.get(drug_name_norm)
            if ref_hit is None and drug_name:
                canon_name = canonicalize_match_name(drug_name)
                if canon_name:
                    ref_hit = ref_by_name.get(canon_name)
            if ref_hit is not None:
                sources.append("local_reference")
                pmda_approved = bool(ref_hit["pmda_approved"])
                pmda_status = "approved" if pmda_approved else "not_approved"
                is_oncology_ref = bool(ref_hit["is_oncology"])
                is_sarcoma_ref = bool(ref_hit["is_sarcoma_approved"])
                if ref_hit["approved_indications"]:
                    approved_indications = ref_hit["approved_indications"]
                if ref_hit["route"] and not route:
                    route = ref_hit["route"]

            # 2. External API lookup only for promising non-pan-toxic sarcoma-sensitive hits.
            fdr_val = float(row.get("fdr", 1.0)) if pd.notna(row.get("fdr", 1.0)) else 1.0
            mean_diff = float(row.get("mean_diff", 0.0)) if pd.notna(row.get("mean_diff", 0.0)) else 0.0
            is_pan_toxic_flag = bool(row.get("is_pan_toxic", False))
            should_lookup = (
                (a_cfg.enable_chembl_api or a_cfg.enable_kegg_api)
                and (not is_withdrawn)
                and (not is_pan_toxic_flag)
                and mean_diff < 0.0
                and fdr_val < config.statistics.api_lookup_fdr_threshold
            )

            if should_lookup:
                cache_key = _make_cache_key(inchikey, smiles, drug_name_norm)
                cached = cache.get(cache_key)
                if cached is not None:
                    n_cache_hits += 1
                    chembl_info = cached.get("chembl")
                    kegg_info = cached.get("kegg")
                    chembl_ok = bool(cached.get("chembl_ok", True))
                    kegg_ok = bool(cached.get("kegg_ok", True))
                else:
                    n_api_looked_up += 1
                    chembl_info = None
                    kegg_info = None
                    chembl_ok = True
                    kegg_ok = True
                    if a_cfg.enable_chembl_api:
                        chembl_info, chembl_ok = _query_chembl_with_status(
                            inchikey=inchikey,
                            smiles=smiles,
                            drug_name_norm=drug_name_norm,
                            timeout=a_cfg.api_timeout_seconds,
                            session=active_session,
                        )
                        if a_cfg.api_rate_limit_sleep_seconds > 0:
                            sleep_fn(a_cfg.api_rate_limit_sleep_seconds)
                    if a_cfg.enable_kegg_api:
                        kegg_info, kegg_ok = _query_kegg_with_status(
                            drug_name_norm=drug_name_norm,
                            timeout=a_cfg.api_timeout_seconds,
                            session=active_session,
                        )
                        if a_cfg.api_rate_limit_sleep_seconds > 0:
                            sleep_fn(a_cfg.api_rate_limit_sleep_seconds)
                    # Cache both positive hits and confirmed HTTP-200 misses; do not cache
                    # transient network/HTTP errors so future online runs can retry.
                    if chembl_ok and kegg_ok:
                        cache.set(
                            cache_key,
                            {
                                "chembl": chembl_info,
                                "kegg": kegg_info,
                                "chembl_ok": chembl_ok,
                                "kegg_ok": kegg_ok,
                            },
                        )

                if a_cfg.enable_chembl_api and chembl_ok:
                    if isinstance(chembl_info, dict):
                        sources.append("chembl")
                        if chembl_info.get("withdrawn"):
                            is_withdrawn = True
                        fda_approved = bool(chembl_info.get("fda_approved"))
                        fda_status = "approved" if fda_approved else "not_approved"
                        # ChEMBL route / diagnostic flags (no extra API call).
                        topical = chembl_info.get("topical")
                        oral = chembl_info.get("oral")
                        parenteral = chembl_info.get("parenteral")
                        therapeutic_flag = chembl_info.get("therapeutic_flag")
                        if (topical is True and not oral and not parenteral) or (
                            therapeutic_flag is False
                        ):
                            chembl_non_systemic = True
                        chembl_indication_class = str(chembl_info.get("indication_class", "") or "")
                    else:
                        fda_status = "not_approved"

                if a_cfg.enable_kegg_api and kegg_ok:
                    if isinstance(kegg_info, dict):
                        sources.append("kegg")
                        if kegg_info.get("pmda_approved"):
                            pmda_approved = True
                            pmda_status = "approved"
                    elif pmda_status == "unchecked":
                        pmda_status = "not_approved"

            # Promote Phase 2/3 -> Approved if FDA/PMDA verified & not withdrawn.
            if is_withdrawn:
                is_approved = False
                phase_norm = "Withdrawn"
                fda_approved = False
                pmda_approved = False
                fda_status = "not_approved" if fda_status == "approved" else fda_status
                pmda_status = "not_approved" if pmda_status == "approved" else pmda_status
            else:
                is_approved = is_app_phase or fda_approved or pmda_approved
                if is_approved and not is_app_phase:
                    n_promoted_approved += 1
                    phase_norm = "Approved"

            is_known_sarcoma_drug = is_sarcoma_ref or (drug_name_norm in known_sarcoma_set)
            combined_ind = " ".join([approved_indications, chembl_indication_class]).strip()
            is_onc = has_oncology_indication(combined_ind, is_oncology_flag=is_oncology_ref)
            non_sys = chembl_non_systemic or is_non_systemic(
                route=route,
                indication=combined_ind,
                moa=moa,
                keywords=a_cfg.non_systemic_keywords,
            )
            rep_status = _classify_repurposing_status(
                is_approved=is_approved,
                is_known_sarcoma_drug=is_known_sarcoma_drug,
                pmda_status=pmda_status,
                fda_status=fda_status,
            )

            # Deduplicate sources preserving order.
            unique_sources = list(dict.fromkeys(sources))

            rows_out.append(
                {
                    "clinical_phase_norm": phase_norm,
                    "is_withdrawn": is_withdrawn,
                    "is_approved_from_phase": is_app_phase,
                    "fda_approved": fda_approved,
                    "pmda_approved": pmda_approved,
                    "fda_status": fda_status,
                    "pmda_status": pmda_status,
                    "is_approved": is_approved,
                    "approved_indications": approved_indications,
                    "is_oncology": is_onc,
                    "is_known_sarcoma_drug": is_known_sarcoma_drug,
                    "is_topical_or_non_systemic": non_sys,
                    "approval_source": "+".join(unique_sources),
                    "clinical_repurposing_status": rep_status,
                }
            )
    finally:
        if owned_session is not None:
            owned_session.close()

    cache.save()
    enrichment_df = pd.DataFrame(rows_out, index=df.index)
    out = pd.concat([df, enrichment_df], axis=1)
    stats = {
        "n_api_looked_up": n_api_looked_up,
        "n_cache_hits": n_cache_hits,
        "n_promoted_approved": n_promoted_approved,
        "n_withdrawn_flagged": int(out["is_withdrawn"].sum()),
        "cache_entries": len(cache),
    }
    return out, stats
