"""Step 4i: Auto-generate 1-page visual and Markdown clinical drug dossiers."""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from sarcoma_drug_discovery.analyze_biomarkers import (
    build_genetic_biomarker_status,
    load_omics_gene_matrix,
)
from sarcoma_drug_discovery.config import GeneticBiomarkerSpec, PipelineConfig
from sarcoma_drug_discovery.preprocess import (
    canonicalize_match_name,
    normalize_drug_name,
    slugify_subtype,
)

logger = logging.getLogger(__name__)

_EXCLUDED_PK_TIERS = {
    "Unlikely (Non-systemic/GI)",
    "Inactive in Secondary (>10 uM)",
}
_STRICT_EXCLUDED_PK_TIERS = {
    *_EXCLUDED_PK_TIERS,
    "Unlikely (<0.25x)",
    "Unmatched",
}
_SLFN11_MOA_KEYWORDS = (
    "parp",
    "topoisomerase",
    "dna",
    "alkylat",
    "antimetabolite",
    "nucleoside",
    "dhfr",
    "folate",
    "thymidylate",
    "platinum",
    "crosslink",
    "quinolone",
)


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _to_float(val: object) -> float:
    try:
        fv = float(val)  # type: ignore[arg-type]
        return fv if np.isfinite(fv) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _fmt_num(val: object, digits: int = 2) -> str:
    fv = _to_float(val)
    if not np.isfinite(fv):
        return "NA"
    if abs(fv) > 0 and abs(fv) < 0.001:
        return f"{fv:.2e}"
    return f"{fv:.{digits}f}"


def _fmt_ic50_label(val: object, max_dose_uM: float = 10.0) -> str:
    fv = _to_float(val)
    if not np.isfinite(fv):
        return "Unmeasured"
    if fv >= max_dose_uM:
        return f">{max_dose_uM:g} µM"
    if fv < 0.01:
        return f"{fv:.4f} µM"
    if fv < 0.1:
        return f"{fv:.3f} µM"
    return f"{fv:.2f} µM"


def _fmt_ratio_label(ratio: object, bound_type: object = "") -> str:
    fv = _to_float(ratio)
    if not np.isfinite(fv):
        return "NA"
    bt = _clean_str(bound_type)
    prefix = "<=" if "upper" in bt.lower() or "lower_bound" in bt.lower() else ""
    if 0 < fv < 0.01:
        return f"{prefix}{fv:.1e}x"
    return f"{prefix}{fv:.2f}x"


def _fmt_pk_tier(tier: object, notes: object = "", *, ascii_only: bool = False) -> str:
    t = _clean_str(tier) or "Unmatched"
    n = _clean_str(notes)
    if t.startswith("Reachable") and ("lonsurf" in n.lower() or "tipiracil" in n.lower()):
        suffix = "(req. Lonsurf/tipiracil)" if ascii_only else "(要Lonsurf配合)"
        return f"{t} {suffix}"
    return t


def evaluate_prism_4pl(
    doses: np.ndarray,
    *,
    upper_limit: float,
    lower_limit: float,
    ec50: float,
    slope: float,
) -> np.ndarray:
    """Evaluate Broad PRISM Secondary 4PL curve: lower + (upper - lower) / (1 + (c / ec50)**slope)."""
    d = np.asarray(doses, dtype=np.float64)
    if not (
        np.isfinite(upper_limit)
        and np.isfinite(lower_limit)
        and np.isfinite(ec50)
        and np.isfinite(slope)
        and ec50 > 0.0
    ):
        return np.full(d.shape, np.nan, dtype=np.float64)
    with np.errstate(all="ignore"):
        log_ratio = np.where(d > 0.0, np.log(d) - np.log(ec50), -50.0)
        exponent = np.clip(slope * log_ratio, -50.0, 50.0)
        y = lower_limit + (upper_limit - lower_limit) / (1.0 + np.exp(exponent))
    return np.clip(y, -0.5, 1.5)


def _pk_priority_rank(tier: str) -> int:
    if tier.startswith("Reachable (>=1x)"):
        return 0
    if tier.startswith("Reachable"):
        return 1
    if tier.startswith("Borderline"):
        return 2
    if "Unmeasured" in tier:
        return 3
    if tier.startswith("Unlikely"):
        return 4
    return 5


def select_dossier_candidates(
    results_dir: Path,
    config: PipelineConfig,
) -> list[dict[str, Any]]:
    """Deterministically select clinical dossier candidates across 4 tracks."""
    d_cfg = config.dossiers
    candidates: dict[str, dict[str, Any]] = {}

    def _register(
        drug_name: str,
        *,
        focus_subtype: str,
        reason: str,
        track_order: int,
        pk_tier: str = "",
        pk_ratio: float = np.nan,
        biomarker_type: str = "",
        biomarker_name: str = "",
        biomarker_row: dict[str, Any] | None = None,
        prefer_replace_subtype: bool = False,
    ) -> None:
        key = normalize_drug_name(drug_name)
        if not key:
            return
        if key in candidates:
            entry = candidates[key]
            if reason not in entry["selection_reasons"]:
                entry["selection_reasons"].append(reason)
            if track_order < entry["track_order"]:
                entry["track_order"] = track_order
            if prefer_replace_subtype and focus_subtype:
                entry["focus_subtype"] = focus_subtype
            if biomarker_type and not entry["biomarker_type"]:
                entry["biomarker_type"] = biomarker_type
                entry["biomarker_name"] = biomarker_name
                entry["biomarker_row"] = biomarker_row
            if pk_tier and _pk_priority_rank(pk_tier) < _pk_priority_rank(entry["pk_tier_hint"]):
                entry["pk_tier_hint"] = pk_tier
            if np.isfinite(pk_ratio) and (
                not np.isfinite(entry["pk_ratio_hint"]) or pk_ratio > entry["pk_ratio_hint"]
            ):
                entry["pk_ratio_hint"] = pk_ratio
            return

        candidates[key] = {
            "norm_name": key,
            "slug": slugify_subtype(key, max_len=40),
            "drug_name": drug_name.upper() if drug_name.islower() else drug_name,
            "focus_subtype": focus_subtype or "pan_sarcoma",
            "selection_reasons": [reason],
            "track_order": track_order,
            "pk_tier_hint": pk_tier,
            "pk_ratio_hint": pk_ratio,
            "biomarker_type": biomarker_type,
            "biomarker_name": biomarker_name,
            "biomarker_row": biomarker_row,
        }

    # Track A: Primary Approved + PK Reachable/Borderline (fallback: top 5 approved if PK absent)
    app_paths = sorted(
        results_dir.glob("drug_candidates_approved_*.csv"),
        key=lambda p: (0 if "pan_sarcoma" in p.stem else 1, p.stem),
    )
    approved_subtypes_map: dict[str, list[str]] = {}
    has_pk_col = False
    track_a_pk_rows: list[tuple[str, pd.Series]] = []
    track_a_fallback: list[tuple[str, pd.Series]] = []
    for p in app_paths:
        slug = p.stem.removeprefix("drug_candidates_approved_")
        df = _read_csv_safe(p)
        if df.empty:
            continue
        if "pk_feasibility_tier" in df.columns:
            has_pk_col = True
        for _, r in df.iterrows():
            dkey = normalize_drug_name(_clean_str(r.get("drug_name")))
            if dkey and slug not in approved_subtypes_map.setdefault(dkey, []):
                approved_subtypes_map[dkey].append(slug)
            pk_t = _clean_str(r.get("pk_feasibility_tier"))
            if d_cfg.exclude_non_systemic_pk and pk_t in _EXCLUDED_PK_TIERS:
                continue
            if pk_t.startswith(("Reachable", "Borderline")):
                track_a_pk_rows.append((slug, r))
            elif len(track_a_fallback) < 5:
                track_a_fallback.append((slug, r))

    if has_pk_col and track_a_pk_rows:
        track_a_pk_rows.sort(
            key=lambda x: (
                _pk_priority_rank(_clean_str(x[1].get("pk_feasibility_tier"))),
                -_to_float(x[1].get("pk_unbound_cmax_to_ic50_ratio"))
                if np.isfinite(_to_float(x[1].get("pk_unbound_cmax_to_ic50_ratio")))
                else 0.0,
                _clean_str(x[1].get("drug_name")),
            )
        )
        for slug, r in track_a_pk_rows:
            _register(
                _clean_str(r.get("drug_name")),
                focus_subtype=slug,
                reason=f"Primary Approved ({slug})",
                track_order=1,
                pk_tier=_clean_str(r.get("pk_feasibility_tier")),
                pk_ratio=_to_float(r.get("pk_unbound_cmax_to_ic50_ratio")),
            )
    else:
        for slug, r in track_a_fallback:
            _register(
                _clean_str(r.get("drug_name")),
                focus_subtype=slug,
                reason=f"Primary Approved ({slug})",
                track_order=1,
                pk_tier=_clean_str(r.get("pk_feasibility_tier")),
                pk_ratio=_to_float(r.get("pk_unbound_cmax_to_ic50_ratio")),
            )

    # Track B: Secondary FDR-validated + PK Reachable/Borderline
    if d_cfg.include_secondary_fdr_hits:
        sec_paths = sorted(
            results_dir.glob("drug_secondary_summary_*.csv"),
            key=lambda p: (0 if "pan_sarcoma" in p.stem else 1, p.stem),
        )
        for p in sec_paths:
            slug = p.stem.removeprefix("drug_secondary_summary_")
            df = _read_csv_safe(p)
            if df.empty or "sec_fdr_validated" not in df.columns:
                continue
            sub = df[df["sec_fdr_validated"].fillna(False).astype(bool)].copy()
            if "pk_feasibility_tier" in sub.columns:
                sub = sub[
                    sub["pk_feasibility_tier"]
                    .fillna("")
                    .astype(str)
                    .str.startswith(("Reachable", "Borderline"))
                ]
            for _, r in sub.iterrows():
                dname = _clean_str(r.get("drug_name"))
                pk_t = _clean_str(r.get("pk_feasibility_tier"))
                _register(
                    dname,
                    focus_subtype=slug,
                    reason=f"Secondary FDR ({slug})",
                    track_order=2,
                    pk_tier=pk_t,
                    pk_ratio=_to_float(r.get("pk_unbound_cmax_to_ic50_ratio")),
                    prefer_replace_subtype=(pk_t.startswith("Reachable") and slug != "pan_sarcoma"),
                )

    # Track C: Biomarker-stratified FDR-significant hits
    if d_cfg.include_biomarker_hits:
        bg_df = _read_csv_safe(results_dir / "biomarker_genetic_drug_stratification.csv")
        if not bg_df.empty and "is_significant_hit" in bg_df.columns:
            sig_g = bg_df[bg_df["is_significant_hit"].fillna(False).astype(bool)]
            for _, r in sig_g.iterrows():
                if bool(r.get("is_pan_toxic", False)) if pd.notna(r.get("is_pan_toxic")) else False:
                    continue
                pk_t = _clean_str(r.get("pk_feasibility_tier"))
                if d_cfg.exclude_non_systemic_pk and pk_t in (*_EXCLUDED_PK_TIERS, "Unlikely (<0.25x)"):
                    continue
                bm_name = _clean_str(r.get("biomarker_name"))
                _register(
                    _clean_str(r.get("drug_name")),
                    focus_subtype="pan_sarcoma",
                    reason=f"Biomarker Genetic ({bm_name})",
                    track_order=3,
                    pk_tier=pk_t,
                    pk_ratio=_to_float(r.get("pk_unbound_cmax_to_ic50_ratio")),
                    biomarker_type="genetic",
                    biomarker_name=bm_name,
                    biomarker_row=r.to_dict(),
                )

        be_df = _read_csv_safe(results_dir / "biomarker_expression_drug_correlations.csv")
        if not be_df.empty and "is_significant_hit" in be_df.columns:
            sig_e = be_df[be_df["is_significant_hit"].fillna(False).astype(bool)]
            for _, r in sig_e.iterrows():
                if bool(r.get("is_pan_toxic", False)) if pd.notna(r.get("is_pan_toxic")) else False:
                    continue
                pk_t = _clean_str(r.get("pk_feasibility_tier"))
                if has_pk_col and d_cfg.exclude_non_systemic_pk and pk_t in _STRICT_EXCLUDED_PK_TIERS:
                    continue
                bm_gene = _clean_str(r.get("biomarker_gene"))
                _register(
                    _clean_str(r.get("drug_name")),
                    focus_subtype="pan_sarcoma",
                    reason=f"Biomarker Expr ({bm_gene})",
                    track_order=3,
                    pk_tier=pk_t,
                    pk_ratio=_to_float(r.get("pk_unbound_cmax_to_ic50_ratio")),
                    biomarker_type="expression",
                    biomarker_name=bm_gene,
                    biomarker_row=r.to_dict(),
                )

    # Track D: Explicit user-configured include_drugs
    if d_cfg.include_drugs:
        all_drug_dfs = {
            p.stem.removeprefix("drug_candidates_all_"): _read_csv_safe(p)
            for p in sorted(results_dir.glob("drug_candidates_all_*.csv"))
        }
        for req in d_cfg.include_drugs:
            req_norm = normalize_drug_name(req)
            if not req_norm:
                continue
            found_slug = "pan_sarcoma"
            found_name = req.strip().upper()
            pk_t = ""
            pk_r = np.nan
            for slug in sorted(all_drug_dfs.keys(), key=lambda s: (0 if s == "pan_sarcoma" else 1, s)):
                df = all_drug_dfs[slug]
                if df.empty or "drug_name" not in df.columns:
                    continue
                hits = df[df["drug_name"].map(normalize_drug_name) == req_norm]
                if not hits.empty:
                    hr = hits.iloc[0]
                    found_slug = slug
                    found_name = _clean_str(hr.get("drug_name")) or found_name
                    pk_t = _clean_str(hr.get("pk_feasibility_tier"))
                    pk_r = _to_float(hr.get("pk_unbound_cmax_to_ic50_ratio"))
                    break
            _register(
                found_name,
                focus_subtype=found_slug,
                reason="Manual include_drugs",
                track_order=4,
                pk_tier=pk_t,
                pk_ratio=pk_r,
            )

    # Annotate cross-subtype Primary Approved evidence (e.g., NIRAPARIB in pan_sarcoma Primary + ewing Secondary)
    for dkey, entry in candidates.items():
        for app_slug in approved_subtypes_map.get(dkey, []):
            label = f"Primary Approved ({app_slug})"
            if label not in entry["selection_reasons"]:
                entry["selection_reasons"].append(label)

    ordered = sorted(
        candidates.values(),
        key=lambda c: (
            c["track_order"],
            _pk_priority_rank(c["pk_tier_hint"]),
            -c["pk_ratio_hint"] if np.isfinite(c["pk_ratio_hint"]) else 0.0,
            c["drug_name"],
        ),
    )
    return ordered[: d_cfg.max_candidates]


def _load_selected_secondary_curves(
    sec_path: Path,
    canon_targets: set[str],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Load and screen-prioritize raw 4PL secondary curves only for selected candidates."""
    out_cols = [
        "canon_name",
        "depmap_id",
        "screen_id",
        "upper_limit",
        "lower_limit",
        "slope",
        "ec50",
        "ic50",
        "auc",
        "r2",
    ]
    if not sec_path.exists() or not canon_targets:
        return pd.DataFrame(columns=out_cols)

    sec_cfg = config.statistics.secondary
    header = pd.read_csv(sec_path, nrows=0).columns.tolist()
    needed = [c for c in [*out_cols, "name", "passed_str_profiling"] if c in header and c != "canon_name"]
    raw = pd.read_csv(sec_path, usecols=needed, low_memory=False)
    if raw.empty or "name" not in raw.columns:
        return pd.DataFrame(columns=out_cols)

    raw["canon_name"] = raw["name"].map(canonicalize_match_name)
    df = raw[raw["canon_name"].isin(canon_targets)].copy()
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    if sec_cfg.exclude_failed_str_profiling and "passed_str_profiling" in df.columns:
        sc = df["passed_str_profiling"]
        if sc.dtype == object:
            ok = ~sc.fillna("").astype(str).str.strip().str.lower().isin({"false", "0", "f", "no"})
        else:
            ok = sc.fillna(True).astype(bool)
        df = df[ok].copy()

    df["depmap_id"] = df["depmap_id"].fillna("").astype(str).str.strip()
    df["screen_id"] = df["screen_id"].fillna("").astype(str).str.strip()
    prefer = sec_cfg.prefer_screen_id.strip().upper()
    df["_prio"] = np.where(df["screen_id"].str.upper() == prefer, 0, 1)
    for col in ("upper_limit", "lower_limit", "slope", "ec50", "ic50", "auc", "r2"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df = (
        df.sort_values(by=["canon_name", "depmap_id", "_prio", "r2"], ascending=[True, True, True, False], na_position="last")
        .drop_duplicates(subset=["canon_name", "depmap_id"], keep="first")
        .drop(columns=["_prio"])
        .reset_index(drop=True)
    )
    return df[[c for c in out_cols if c in df.columns]]


def _build_caveats_list(rec: dict[str, Any], config: PipelineConfig | None = None) -> list[str]:
    notes: list[str] = []
    norm = rec["norm_name"]
    pk_notes = _clean_str(rec.get("pk_notes"))
    pk_tier = _clean_str(rec.get("pk_feasibility_tier"))
    if "lonsurf" in pk_notes.lower() or "tipiracil" in pk_notes.lower() or norm == "trifluridine":
        notes.append("Single-agent trifluridine degrades rapidly in vivo; requires tipiracil (Lonsurf/TAS-102).")
    if norm == "talazoparib":
        notes.append("Long terminal t1/2 (~90 h) & tumor accumulation may exceed peak unbound Cmax ratio.")
    if rec.get("focus_is_pan_toxic"):
        notes.append("Flagged pan-toxic in single-dose Primary (control median < -1.5); rescued in 8-point Secondary dose-response.")
    if np.isnan(_to_float(rec.get("sec_ic50_sarcoma_median_uM"))):
        notes.append("PRISM Secondary 19Q4 dose-response unmeasured; wet-lab IC50 assay required before PK gating.")
    if rec.get("pk_is_fu_upper_bound"):
        notes.append("PPB reported as lower bound (e.g. >95%); unbound Cmax is conservative upper bound (<=).")
    if pk_tier.startswith("Borderline"):
        notes.append("Borderline PK ratio (0.25-1x); evaluate AUC/t1/2, combination synergy, or exposure window.")
    if config is not None:
        tgt_raw = _clean_str(rec.get("target"))
        if tgt_raw:
            tgt_tokens = {tok.strip().upper() for part in tgt_raw.split(";") for tok in part.split(",") if tok.strip()}
            prolif_set = {g.strip().upper() for g in config.statistics.confounders.proliferation_genes}
            overlap = sorted(tgt_tokens & prolif_set)
            if overlap:
                notes.append(f"Targets proliferation-score gene(s) ({', '.join(overlap)}); HC3 prolif adjustment may partially over-adjust.")
    if rec.get("biomarker_type") == "genetic":
        notes.append(f"Patient stratification required via {rec['biomarker_name']} biomarker assay.")
    elif rec.get("biomarker_type") == "expression":
        notes.append(f"Biomarker-enriched response correlated with {rec['biomarker_name']} mRNA expression.")
    if not notes:
        notes.append("Peak Cmax-based assessment only; confirm t1/2, AUC, myelotoxicity & PDX efficacy.")
    return notes


def _wrap_kv(label: str, value: str, width: int = 68) -> list[str]:
    prefix = f"{label}: "
    wrapped = textwrap.wrap(value, width=max(20, width - len(prefix))) or ["NA"]
    out = [prefix + wrapped[0]]
    indent = " " * min(len(prefix), 16)
    for ln in wrapped[1:3]:
        out.append(indent + ln)
    return out


def plot_drug_dossier(
    rec: dict[str, Any],
    *,
    subtype_groups: list[tuple[str, str, np.ndarray]],
    sec_sarc_curves: pd.DataFrame,
    sec_ctrl_curves: pd.DataFrame,
    bm_panel: dict[str, Any],
    config: PipelineConfig,
    out_path: Path,
) -> None:
    """Render 1-page 4-panel clinical drug dossier PNG."""
    fig = plt.figure(figsize=(15.5, 10.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.25, left=0.06, right=0.97, top=0.88, bottom=0.07)

    drug_title = rec["drug_name"]
    focus_sub = rec["focus_subtype"]
    phase = _clean_str(rec.get("clinical_phase_norm")) or "Unknown"
    fda_s = _clean_str(rec.get("fda_status")) or "unchecked"
    pmda_s = _clean_str(rec.get("pmda_status")) or "unchecked"
    pk_disp = _fmt_pk_tier(rec.get("pk_feasibility_tier"), rec.get("pk_notes"), ascii_only=True)
    conf_s = _clean_str(rec.get("confounder_status")) or "Not Evaluated"
    reasons_s = " + ".join(rec["selection_reasons"])

    fig.suptitle(
        f"Clinical Dossier — {drug_title}  [{focus_sub}]",
        fontsize=15.5,
        fontweight="bold",
        y=0.955,
        color="#1a1a1a",
    )
    fig.text(
        0.5,
        0.916,
        f"Phase: {phase}  |  FDA: {fda_s} / PMDA: {pmda_s}  |  PK: {pk_disp}  |  HC3: {conf_s}  |  Selected via: {reasons_s}",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#444444",
    )

    rng = np.random.default_rng(config.random_seed)

    # --- Panel A: Subtype PRISM Primary sensitivity boxplot ---
    ax_a = fig.add_subplot(gs[0, 0])
    if subtype_groups:
        labels_a = [f"{lbl}\n(n={len(arr)})" for _, lbl, arr in subtype_groups]
        data_a = [arr for _, _, arr in subtype_groups]
        bp = ax_a.boxplot(
            data_a,
            patch_artist=True,
            showfliers=False,
            widths=0.58,
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for idx, (patch, (slug, _, arr)) in enumerate(zip(bp["boxes"], subtype_groups), start=1):
            is_focus = slug == focus_sub
            patch.set_facecolor("#d62728" if is_focus else ("#b0b8c1" if slug == "control" else "#4e79a7"))
            patch.set_alpha(0.75 if is_focus else 0.55)
            patch.set_edgecolor("#8c1111" if is_focus else "#333333")
            patch.set_linewidth(1.5 if is_focus else 0.8)
            jitter = rng.uniform(-0.18, 0.18, size=len(arr))
            ax_a.scatter(
                np.full(len(arr), idx) + jitter,
                arr,
                s=10 if slug == "control" else 22,
                color="#222222" if not is_focus else "#8c1111",
                alpha=0.22 if slug == "control" else 0.72,
                edgecolors="none",
                zorder=3,
            )
        ax_a.axhline(0.0, color="#666666", ls=":", lw=0.9)
        ax_a.axhline(-1.5, color="#999999", ls="--", lw=0.9, label="Pan-toxic ref (-1.5)")
        ax_a.set_xticks(range(1, len(labels_a) + 1))
        ax_a.set_xticklabels(labels_a, fontsize=8.0)
        ax_a.set_ylabel("PRISM Primary Viability (log2FC)")
        ax_a.set_title("A. Subtype Sensitivity Profile (PRISM Primary)", fontsize=10.8, fontweight="bold", loc="left")
        ax_a.legend(loc="lower left", fontsize=7.5, frameon=True)
        ax_a.grid(axis="y", ls=":", alpha=0.35)
    else:
        ax_a.text(0.5, 0.5, "No PRISM Primary matrix data available.", ha="center", va="center", color="#666666")
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        ax_a.set_title("A. Subtype Sensitivity Profile", fontsize=10.8, fontweight="bold", loc="left")

    # --- Panel B: Secondary 4PL dose-response curves + clinical unbound Cmax ---
    ax_b = fig.add_subplot(gs[0, 1])
    sec_cfg = config.statistics.secondary
    cmax = _to_float(rec.get("pk_unbound_cmax_uM"))
    is_upper = bool(rec.get("pk_is_fu_upper_bound", False)) if pd.notna(rec.get("pk_is_fu_upper_bound")) else False
    ic50_med = _to_float(rec.get("sec_ic50_sarcoma_median_uM"))

    has_sec_curves = not sec_sarc_curves.empty
    if has_sec_curves:
        lo_x = sec_cfg.min_dose_uM
        hi_x = sec_cfg.max_dose_uM
        if np.isfinite(cmax) and cmax > 0:
            lo_x = min(lo_x, max(cmax * 0.4, 1e-4))
            hi_x = max(hi_x, min(cmax * 2.5, 1e2))
        doses = np.geomspace(lo_x, hi_x, 120)

        sarc_ys = []
        n_inv_sarc = 0
        for row in sec_sarc_curves.itertuples(index=False):
            sl_v = float(row.slope)
            y = evaluate_prism_4pl(
                doses,
                upper_limit=float(row.upper_limit),
                lower_limit=float(row.lower_limit),
                ec50=float(row.ec50),
                slope=sl_v,
            )
            if not np.all(np.isfinite(y)):
                continue
            if not np.isfinite(sl_v) or sl_v <= 0.0:
                n_inv_sarc += 1
                ax_b.plot(doses, y, color="#999999", ls=":", alpha=0.55, lw=1.0, zorder=1)
                continue
            sarc_ys.append(y)
            ax_b.plot(doses, y, color="#d62728", alpha=0.25, lw=1.0, zorder=2)

        if sarc_ys:
            med_s = np.nanmedian(np.vstack(sarc_ys), axis=0)
            inv_tag = f" ({n_inv_sarc} inv. excl.)" if n_inv_sarc > 0 else ""
            ax_b.plot(
                doses,
                med_s,
                color="#d62728",
                lw=2.6,
                label=f"{rec.get('sec_curve_label', focus_sub)} median (n={len(sarc_ys)}){inv_tag}",
                zorder=4,
            )

        ctrl_ys = []
        if not sec_ctrl_curves.empty:
            for row in sec_ctrl_curves.itertuples(index=False):
                sl_v = float(row.slope)
                if not np.isfinite(sl_v) or sl_v <= 0.0:
                    continue
                y = evaluate_prism_4pl(
                    doses,
                    upper_limit=float(row.upper_limit),
                    lower_limit=float(row.lower_limit),
                    ec50=float(row.ec50),
                    slope=sl_v,
                )
                if np.all(np.isfinite(y)):
                    ctrl_ys.append(y)
        if ctrl_ys:
            med_c = np.nanmedian(np.vstack(ctrl_ys), axis=0)
            ax_b.plot(doses, med_c, color="#55606e", ls="--", lw=2.1, label=f"Control median (n={len(ctrl_ys)})", zorder=3)

        ax_b.axhline(0.5, color="#888888", ls=":", lw=1.0, label="50% viability (IC50)")

        if np.isfinite(cmax) and cmax > 0:
            c_col = "#2ca02c" if pk_disp.startswith("Reachable") else ("#e69f00" if pk_disp.startswith("Borderline") else "#b22222")
            c_lbl = f"Unbound Cmax ({'<=' if is_upper else ''}{_fmt_num(cmax, 3)} µM)"
            ax_b.axvline(cmax, color=c_col, lw=2.2, ls="-.", zorder=5, label=c_lbl)
            if is_upper:
                ax_b.axvspan(lo_x, cmax, color=c_col, alpha=0.07, zorder=0)

        ax_b.set_xscale("log")
        ax_b.set_xlim(lo_x, hi_x)
        ax_b.set_ylim(-0.15, 1.30)
        ax_b.set_xlabel("Concentration (µM, log scale)")
        ax_b.set_ylabel("Relative Cell Viability (4PL Fit)")
        ax_b.set_title("B. Secondary Dose-Response & Clinical Unbound Cmax", fontsize=10.8, fontweight="bold", loc="left")
        ax_b.legend(loc="lower left", fontsize=7.4, frameon=True)
        ax_b.grid(True, which="major", ls=":", alpha=0.35)

        info_lines = [
            f"Med IC50: {_fmt_ic50_label(ic50_med, sec_cfg.max_dose_uM)}",
            f"Cmax/IC50: {_fmt_ratio_label(rec.get('pk_unbound_cmax_to_ic50_ratio'), rec.get('pk_ic50_bound_type'))}",
            f"Sec R²: {_fmt_num(rec.get('sec_sarcoma_median_r2'), 2)}",
        ]
        if n_inv_sarc > 0:
            info_lines.append(f"Inv. curves excl.: {n_inv_sarc}")
        # Move info box to upper-left when unbound Cmax line sits in the right half (>0.8 uM)
        if np.isfinite(cmax) and cmax > 0.8:
            box_x, box_ha = 0.02, "left"
        else:
            box_x, box_ha = 0.98, "right"
        ax_b.text(
            box_x,
            0.96,
            "\n".join(info_lines),
            transform=ax_b.transAxes,
            ha=box_ha,
            va="top",
            fontsize=8.0,
            zorder=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.95, "edgecolor": "#bbbbbb"},
        )
    else:
        # Fallback: Primary distribution comparison when Secondary unmeasured
        sarc_arr = next((arr for slug, _, arr in subtype_groups if slug == focus_sub), np.array([]))
        ctrl_arr = next((arr for slug, _, arr in subtype_groups if slug == "control"), np.array([]))
        if len(ctrl_arr) > 0:
            ax_b.hist(ctrl_arr, bins=22, density=True, alpha=0.45, color="#8c96a0", label=f"Control (n={len(ctrl_arr)})")
        if len(sarc_arr) > 0:
            ax_b.hist(sarc_arr, bins=16, density=True, alpha=0.60, color="#d62728", label=f"{focus_sub} (n={len(sarc_arr)})")
        ax_b.axvline(-0.5, color="#444444", ls="--", lw=1.0, label="Activity ref (-0.5)")
        ax_b.set_xlabel("PRISM Primary Viability (log2FC)")
        ax_b.set_ylabel("Density")
        ax_b.set_title("B. PRISM Secondary 19Q4 Unmeasured — Primary Distribution", fontsize=10.3, fontweight="bold", loc="left")
        ax_b.legend(loc="upper left", fontsize=7.8, frameon=True)
        ax_b.grid(axis="y", ls=":", alpha=0.35)

    # --- Panel C: Biomarker stratification / SLFN11 scatter / Confounder bar ---
    ax_c = fig.add_subplot(gs[1, 0])
    mode = bm_panel.get("mode", "confounder")
    if mode == "genetic":
        pos_vals = bm_panel["pos_vals"]
        neg_vals = bm_panel["neg_vals"]
        pos_lbl = bm_panel["pos_lbl"]
        neg_lbl = bm_panel["neg_lbl"]
        bp_c = ax_c.boxplot(
            [pos_vals, neg_vals],
            patch_artist=True,
            showfliers=False,
            widths=0.48,
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for idx, (patch, vals, col) in enumerate(zip(bp_c["boxes"], [pos_vals, neg_vals], ["#9467bd", "#2ca02c"]), start=1):
            patch.set_facecolor(col)
            patch.set_alpha(0.60)
            jit = rng.uniform(-0.14, 0.14, size=len(vals))
            ax_c.scatter(np.full(len(vals), idx) + jit, vals, s=26, color=col, edgecolor="white", linewidths=0.4, zorder=3)
        ax_c.axhline(-0.5, color="#555555", ls="--", lw=0.9)
        ax_c.set_xticks([1, 2])
        ax_c.set_xticklabels([f"{pos_lbl}\n(n={len(pos_vals)})", f"{neg_lbl}\n(n={len(neg_vals)})"], fontsize=8.8)
        ax_c.set_ylabel("PRISM Primary Viability (log2FC)")
        ax_c.set_title(f"C. Genetic Biomarker Stratification ({bm_panel['title']})", fontsize=10.8, fontweight="bold", loc="left")
        stat_txt = (
            f"mean_diff: {_fmt_num(bm_panel.get('mean_diff'), 2)}\n"
            f"within-FDR: {_fmt_num(bm_panel.get('fdr'), 3)}\n"
            f"subtype_adj p: {_fmt_num(bm_panel.get('subtype_adj_p'), 3)}"
        )
        ax_c.text(
            0.97,
            0.95,
            stat_txt,
            transform=ax_c.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
        )
        ax_c.grid(axis="y", ls=":", alpha=0.35)
    elif mode == "expression":
        x = bm_panel["x"]
        y = bm_panel["y"]
        grp = bm_panel["groups"]
        cmap_g = {"Ewing": "#d62728", "Osteo": "#ff7f0e", "RMS": "#1f77b4", "Other": "#7f7f7f"}
        for g_name in ("Other", "Osteo", "RMS", "Ewing"):
            m = np.array([g == g_name for g in grp])
            if np.any(m):
                ax_c.scatter(x[m], y[m], c=cmap_g[g_name], s=42, alpha=0.85, edgecolors="white", linewidths=0.4, label=f"{g_name} (n={int(m.sum())})")
        if len(x) >= 3 and np.std(x) > 0:
            slope_ols, intercept_ols = np.polyfit(x, y, 1)
            xs = np.linspace(float(x.min()), float(x.max()), 50)
            ax_c.plot(xs, slope_ols * xs + intercept_ols, color="#222222", ls="--", lw=1.4)
        ax_c.set_xlabel(f"{bm_panel['gene']} Expression [log2(TPM+1)]")
        ax_c.set_ylabel("PRISM Primary Viability (log2FC)")
        ax_c.set_title(f"C. {bm_panel['gene']} Expression vs Drug Sensitivity (Sarcoma)", fontsize=10.8, fontweight="bold", loc="left")
        rho_v, p_v = stats.spearmanr(x, y) if len(x) >= 4 else (np.nan, np.nan)
        ax_c.text(
            0.97,
            0.95,
            f"Spearman ρ = {_fmt_num(rho_v, 2)}\np = {_fmt_num(p_v, 3)}\nn = {len(x)}",
            transform=ax_c.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
        )
        ax_c.legend(loc="lower left", fontsize=7.4, frameon=True)
        ax_c.grid(True, ls=":", alpha=0.35)
    else:
        # Fallback: HC3 confounder sensitivity bar chart
        bars = [
            ("Unadjusted\nmean_diff", _to_float(rec.get("focus_mean_diff"))),
            ("Tech-Adj β\n(Growth+Prolif)", _to_float(rec.get("tech_adj_beta"))),
            ("Full-Adj β\n(+Age+Sex)", _to_float(rec.get("full_adj_beta"))),
            ("Adherent-only\nmean_diff", _to_float(rec.get("adherent_mean_diff"))),
        ]
        bars = [(lbl, val) for lbl, val in bars if np.isfinite(val)]
        if bars:
            y_pos = np.arange(len(bars))
            vals = [v for _, v in bars]
            ax_c.barh(y_pos, vals, color=["#4e79a7", "#f28e2b", "#d62728", "#59a14f"][: len(bars)], alpha=0.88)
            ax_c.axvline(0.0, color="#333333", lw=0.8)
            ax_c.set_yticks(y_pos)
            ax_c.set_yticklabels([lbl for lbl, _ in bars], fontsize=8.5)
            ax_c.set_xlabel("Effect Size vs Control (negative = sensitive)")
            ax_c.grid(axis="x", ls=":", alpha=0.35)
        else:
            ax_c.text(0.5, 0.5, "No biomarker or confounder adjustment data.", ha="center", va="center", color="#666666")
            ax_c.set_xticks([])
            ax_c.set_yticks([])
        ax_c.set_title("C. Confounder Sensitivity (HC3 Robust OLS)", fontsize=10.8, fontweight="bold", loc="left")

    # --- Panel D: Structured clinical & translational scorecard ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    ax_d.set_title("D. Clinical & Translational Scorecard", fontsize=10.8, fontweight="bold", loc="left")

    # Soft card border
    from matplotlib.patches import FancyBboxPatch
    card = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        0.97,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        transform=ax_d.transAxes,
        facecolor="#f9fafb",
        edgecolor="#d0d7de",
        linewidth=1.1,
    )
    ax_d.add_patch(card)

    sections: list[tuple[str, list[str]]] = [
        (
            "1. Regulatory & MOA",
            [
                *_wrap_kv("Phase / Status", f"{phase} | FDA={fda_s}, PMDA={pmda_s} | {_clean_str(rec.get('clinical_repurposing_status')) or 'NA'}"),
                *_wrap_kv("MOA", _clean_str(rec.get("moa")) or "NA"),
                *_wrap_kv("Targets", _clean_str(rec.get("target")) or "NA"),
            ],
        ),
        (
            "2. PRISM Primary (Single-Dose)",
            [
                *_wrap_kv(
                    f"Focus ({focus_sub})",
                    f"diff={_fmt_num(rec.get('focus_mean_diff'))}, FDR={_fmt_num(rec.get('focus_fdr'), 3)}, pan_toxic={rec.get('focus_is_pan_toxic')}",
                ),
                *_wrap_kv(
                    "Pan-Sarcoma",
                    f"diff={_fmt_num(rec.get('pan_mean_diff'))}, FDR={_fmt_num(rec.get('pan_fdr'), 3)}",
                ),
                *(
                    _wrap_kv(
                        f"Best Sub ({rec['best_subtype_slug']})",
                        f"diff={_fmt_num(rec.get('best_subtype_mean_diff'))}, FDR={_fmt_num(rec.get('best_subtype_fdr'), 3)}",
                    )
                    if rec.get("best_subtype_slug")
                    else []
                ),
            ],
        ),
        (
            "3. PRISM Secondary (8-Point Dose-Response)",
            [
                *_wrap_kv(
                    "Summary",
                    f"n={int(rec['sec_n_sarcoma']) if pd.notna(rec.get('sec_n_sarcoma')) else 0}, "
                    f"AUC diff={_fmt_num(rec.get('sec_auc_diff'))}, Sec FDR={_fmt_num(rec.get('sec_auc_fdr'), 3)}, "
                    f"R²={_fmt_num(rec.get('sec_sarcoma_median_r2'))}",
                ),
                *_wrap_kv(
                    "IC50 (Sarc / Ctrl)",
                    f"{_fmt_ic50_label(ic50_med, sec_cfg.max_dose_uM)} / {_fmt_ic50_label(rec.get('sec_ic50_control_median_uM'), sec_cfg.max_dose_uM)} | Validated={'NA' if pd.isna(rec.get('sec_validated')) else bool(rec.get('sec_validated'))}",
                ),
            ],
        ),
        (
            "4. Clinical PK (Human Unbound Cmax)",
            [
                *_wrap_kv(
                    "Exposure",
                    f"{_clean_str(rec.get('pk_dose_regimen')) or 'NA'} ({_clean_str(rec.get('pk_route')) or 'NA'}) | PPB={_clean_str(rec.get('pk_ppb_raw')) or 'NA'}",
                ),
                *_wrap_kv(
                    "Cmax / IC50",
                    f"Total={_fmt_num(rec.get('pk_total_cmax_uM'), 3)} µM, Unbound={'<=' if is_upper else ''}{_fmt_num(cmax, 3)} µM | Ratio={_fmt_ratio_label(rec.get('pk_unbound_cmax_to_ic50_ratio'), rec.get('pk_ic50_bound_type'))}",
                ),
                *_wrap_kv("PK Feasibility", pk_disp),
            ],
        ),
        (
            "5. Confounder Sensitivity (HC3 OLS)",
            [
                *_wrap_kv(
                    "Models",
                    f"tech_p={_fmt_num(rec.get('tech_adj_p'), 3)}, full_p={_fmt_num(rec.get('full_adj_p'), 3)}, full_FDR={_fmt_num(rec.get('full_adj_fdr'), 3)}",
                ),
                *_wrap_kv("Status / Adherent", f"{conf_s} | adherent_diff={_fmt_num(rec.get('adherent_mean_diff'))}"),
            ],
        ),
        (
            "6. Key Caveats & Translational Next Steps",
            [ln for cv in _build_caveats_list(rec, config)[:4] for ln in textwrap.wrap(f"• {cv}", width=64)[:2]],
        ),
    ]

    y_cur = 0.935
    for header_txt, body_lines in sections:
        ax_d.text(0.03, y_cur, header_txt, transform=ax_d.transAxes, fontsize=8.8, fontweight="bold", color="#0f4c81", va="top")
        y_cur -= 0.036
        for bl in body_lines:
            ax_d.text(0.045, y_cur, bl, transform=ax_d.transAxes, fontsize=7.6, color="#222222", va="top", family="monospace" if ":" in bl and len(bl) < 62 else "sans-serif")
            y_cur -= 0.030
        y_cur -= 0.014

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_dossier_markdown(rec: dict[str, Any], out_path: Path, config: PipelineConfig) -> None:
    slug = rec["slug"]
    dname = rec["drug_name"]
    is_upper = bool(rec.get("pk_is_fu_upper_bound", False)) if pd.notna(rec.get("pk_is_fu_upper_bound")) else False
    cmax = _to_float(rec.get("pk_unbound_cmax_uM"))
    max_dose = config.statistics.secondary.max_dose_uM
    caveats = _build_caveats_list(rec, config)

    lines = [
        f"# 臨床1ページ薬剤ドシエ: {dname}",
        "",
        f"- **主要対象コホート**: `{rec['focus_subtype']}`",
        f"- **選定根拠**: {' / '.join(rec['selection_reasons'])}",
        f"- **臨床相 / 承認**: `{_clean_str(rec.get('clinical_phase_norm')) or 'Unknown'}` (FDA: `{_clean_str(rec.get('fda_status')) or 'unchecked'}`, PMDA: `{_clean_str(rec.get('pmda_status')) or 'unchecked'}`)",
        f"- **PK 実現性**: `{_fmt_pk_tier(rec.get('pk_feasibility_tier'), rec.get('pk_notes'))}`",
        f"- **交絡耐性 (HC3 OLS)**: `{_clean_str(rec.get('confounder_status')) or 'Not Evaluated'}`",
        "",
        f"![{dname} 1-Page Clinical Dossier](dossier_{slug}.png)",
        "",
        "## 定量サマリー",
        "",
        "| 項目 | 値 |",
        "| :--- | :--- |",
        f"| 作用機序 (MOA) | {_clean_str(rec.get('moa')) or '－'} |",
        f"| 既知標的 | {_clean_str(rec.get('target')) or '－'} |",
        f"| 転用区分 | `{_clean_str(rec.get('clinical_repurposing_status')) or '－'}` |",
        f"| Primary ({rec['focus_subtype']}) diff / FDR | `{_fmt_num(rec.get('focus_mean_diff'))}` / `{_fmt_num(rec.get('focus_fdr'), 3)}` (pan_toxic=`{rec.get('focus_is_pan_toxic')}`) |",
        f"| Primary (pan_sarcoma) diff / FDR | `{_fmt_num(rec.get('pan_mean_diff'))}` / `{_fmt_num(rec.get('pan_fdr'), 3)}` |",
        *(
            [
                f"| Primary 最良サブタイプ (`{rec['best_subtype_slug']}`) | `{_fmt_num(rec.get('best_subtype_mean_diff'))}` / FDR=`{_fmt_num(rec.get('best_subtype_fdr'), 3)}` |"
            ]
            if rec.get("best_subtype_slug")
            else []
        ),
        f"| Secondary AUC diff / FDR | `{_fmt_num(rec.get('sec_auc_diff'))}` / `{_fmt_num(rec.get('sec_auc_fdr'), 3)}` (n=`{int(rec['sec_n_sarcoma']) if pd.notna(rec.get('sec_n_sarcoma')) else 0}`) |",
        f"| Secondary IC50 (肉腫 / 対照) | `{_fmt_ic50_label(rec.get('sec_ic50_sarcoma_median_uM'), max_dose)}` / `{_fmt_ic50_label(rec.get('sec_ic50_control_median_uM'), max_dose)}` (R²=`{_fmt_num(rec.get('sec_sarcoma_median_r2'))}`) |",
        f"| 臨床 PK 投与量・経路 | {_clean_str(rec.get('pk_dose_regimen')) or '－'} ({_clean_str(rec.get('pk_route')) or '－'}) |",
        f"| 遊離 Cmax / Sec IC50 | `{'<=' if is_upper else ''}{_fmt_num(cmax, 3)} µM` → **`{_fmt_ratio_label(rec.get('pk_unbound_cmax_to_ic50_ratio'), rec.get('pk_ic50_bound_type'))}`** (PPB: `{_clean_str(rec.get('pk_ppb_raw')) or '－'}`) |",
        f"| 交絡補正 (技術p / 全p / 全FDR) | `{_fmt_num(rec.get('tech_adj_p'), 3)}` / `{_fmt_num(rec.get('full_adj_p'), 3)}` / `{_fmt_num(rec.get('full_adj_fdr'), 3)}` (接着株diff=`{_fmt_num(rec.get('adherent_mean_diff'))}`) |",
        "",
        "## 臨床解釈上の留意点・推奨次ステップ",
        "",
        *[f"- {c}" for c in caveats],
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _build_record_metadata(
    cand: dict[str, Any],
    all_drug_dfs: dict[str, pd.DataFrame],
    sec_summary_dfs: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    rec = dict(cand)
    norm = cand["norm_name"]
    focus = cand["focus_subtype"]

    def _find_row(df: pd.DataFrame) -> pd.Series | None:
        if df.empty or "drug_name" not in df.columns:
            return None
        hits = df[df["drug_name"].map(normalize_drug_name) == norm]
        return hits.iloc[0] if not hits.empty else None

    focus_row = _find_row(all_drug_dfs.get(focus, pd.DataFrame()))
    pan_row = _find_row(all_drug_dfs.get("pan_sarcoma", pd.DataFrame()))
    sec_row = _find_row(sec_summary_dfs.get(focus, pd.DataFrame()))
    if sec_row is None:
        sec_row = _find_row(sec_summary_dfs.get("pan_sarcoma", pd.DataFrame()))

    base = focus_row if focus_row is not None else pan_row
    if base is not None:
        for col in (
            "compound_key",
            "clinical_phase_norm",
            "clinical_repurposing_status",
            "fda_status",
            "pmda_status",
            "moa",
            "target",
            "tech_adj_beta",
            "tech_adj_p",
            "full_adj_beta",
            "full_adj_p",
            "full_adj_fdr",
            "adherent_mean_diff",
            "confounder_status",
        ):
            rec[col] = base.get(col)
    if focus_row is not None:
        rec["focus_mean_diff"] = focus_row.get("mean_diff")
        rec["focus_fdr"] = focus_row.get("fdr")
        rec["focus_is_pan_toxic"] = bool(focus_row.get("is_pan_toxic", False)) if pd.notna(focus_row.get("is_pan_toxic")) else False
    else:
        rec["focus_mean_diff"] = np.nan
        rec["focus_fdr"] = np.nan
        rec["focus_is_pan_toxic"] = False

    if pan_row is not None:
        rec["pan_mean_diff"] = pan_row.get("mean_diff")
        rec["pan_fdr"] = pan_row.get("fdr")
        if not rec.get("compound_key"):
            rec["compound_key"] = pan_row.get("compound_key")
    else:
        rec["pan_mean_diff"] = np.nan
        rec["pan_fdr"] = np.nan

    # When focus is pan_sarcoma, also capture the strongest significant subtype Primary hit (e.g., VORELOXIN in ewing_sarcoma)
    rec["best_subtype_slug"] = ""
    rec["best_subtype_mean_diff"] = np.nan
    rec["best_subtype_fdr"] = np.nan
    if focus == "pan_sarcoma":
        best_fdr = 0.05
        for sub_slug, sub_df in sorted(all_drug_dfs.items()):
            if sub_slug == "pan_sarcoma":
                continue
            sr = _find_row(sub_df)
            if sr is None:
                continue
            s_diff = _to_float(sr.get("mean_diff"))
            s_fdr = _to_float(sr.get("fdr"))
            if np.isfinite(s_diff) and s_diff < 0.0 and np.isfinite(s_fdr) and s_fdr < best_fdr:
                best_fdr = s_fdr
                rec["best_subtype_slug"] = sub_slug
                rec["best_subtype_mean_diff"] = s_diff
                rec["best_subtype_fdr"] = s_fdr

    # Secondary & PK fields: prefer sec_summary row for focus subtype when present
    src_sec = sec_row if sec_row is not None else base
    if src_sec is not None:
        for col in (
            "sec_n_sarcoma",
            "sec_auc_diff",
            "sec_auc_fdr",
            "sec_ic50_sarcoma_median_uM",
            "sec_ic50_control_median_uM",
            "sec_sarcoma_median_r2",
            "sec_validated",
            "sec_fdr_validated",
            "pk_dose_regimen",
            "pk_route",
            "pk_total_cmax_uM",
            "pk_ppb_raw",
            "pk_is_fu_upper_bound",
            "pk_unbound_cmax_uM",
            "pk_unbound_cmax_to_ic50_ratio",
            "pk_ic50_bound_type",
            "pk_feasibility_tier",
            "pk_notes",
        ):
            val = src_sec.get(col)
            if pd.isna(val) and base is not None and col in base.index:
                val = base.get(col)
            rec[col] = val

    return rec


def run_generate_dossiers(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Execute Step 4i: Auto-generate 1-page visual & Markdown dossiers for top candidates."""
    base_dir = Path(base_dir)
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    dossier_dir = results_dir / "dossiers"
    audit_path = proc_dir / "dossier_audit.json"

    if not config.dossiers.enabled:
        if audit_path.exists():
            audit_path.unlink()
        logger.info("Dossier step skipped (enabled=False).")
        return {}

    summary_path = proc_dir / "preprocess_summary.json"
    if not summary_path.exists():
        if audit_path.exists():
            audit_path.unlink()
        logger.warning("Dossier step skipped: missing preprocess_summary.json.")
        return {}

    candidates = select_dossier_candidates(results_dir, config)
    if not candidates:
        logger.warning("No candidates matched dossier selection criteria.")
        audit = {"enabled": True, "n_dossiers": 0, "dossiers": []}
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return audit

    dossier_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cohorts = summary.get("cohorts", {})
    p_cohort = cohorts.get("prism", {})
    p_subtypes = p_cohort.get("subtypes", {})
    ctrl_ids = list(p_cohort.get("control_ids", []))
    pan_ids = list(p_subtypes.get("pan_sarcoma", {}).get("model_ids", []))

    prism_df = _read_csv_safe(proc_dir / "prism_matrix.csv")
    if not prism_df.empty:
        prism_df = prism_df.set_index(prism_df.columns[0])
        prism_df.index = prism_df.index.astype(str)

    fusion_cat = _read_csv_safe(results_dir / "fusion_cell_line_catalog.csv")
    model_df = _read_csv_safe(raw_dir / (config.data.files.model.filename or "Model.csv"))
    disease_map: dict[str, str] = {}
    if not model_df.empty and "ModelID" in model_df.columns and "OncotreePrimaryDisease" in model_df.columns:
        disease_map = dict(zip(model_df["ModelID"].astype(str), model_df["OncotreePrimaryDisease"].fillna("").astype(str)))

    all_drug_dfs = {
        p.stem.removeprefix("drug_candidates_all_"): _read_csv_safe(p)
        for p in sorted(results_dir.glob("drug_candidates_all_*.csv"))
    }
    sec_summary_dfs = {
        p.stem.removeprefix("drug_secondary_summary_"): _read_csv_safe(p)
        for p in sorted(results_dir.glob("drug_secondary_summary_*.csv"))
    }

    records = [_build_record_metadata(c, all_drug_dfs, sec_summary_dfs) for c in candidates]

    # Load only Secondary curves for selected candidates
    sec_filename = config.data.files.prism_secondary.filename
    sec_curves = pd.DataFrame()
    if sec_filename and (raw_dir / sec_filename).exists():
        canon_targets = {canonicalize_match_name(r["drug_name"]) for r in records}
        sec_curves = _load_selected_secondary_curves(raw_dir / sec_filename, canon_targets, config)

    # Load only required expression genes (SLFN11 + any matched expression biomarker)
    needed_expr_genes: set[str] = {"SLFN11"}
    needed_genetic_specs: dict[str, GeneticBiomarkerSpec] = {}
    spec_by_name = {s.name: s for s in config.statistics.biomarkers.genetic_biomarkers}
    for r in records:
        if r.get("biomarker_type") == "expression" and r.get("biomarker_name"):
            needed_expr_genes.add(str(r["biomarker_name"]).upper())
        elif r.get("biomarker_type") == "genetic" and r.get("biomarker_name") in spec_by_name:
            needed_genetic_specs[r["biomarker_name"]] = spec_by_name[r["biomarker_name"]]

    expr_df = pd.DataFrame()
    expr_file = config.data.files.omics_expression.filename
    if expr_file and (raw_dir / expr_file).exists():
        expr_df = load_omics_gene_matrix(raw_dir / expr_file, genes=needed_expr_genes)

    # Load genetic matrices only when a genetic biomarker hit is selected
    mut_dam, mut_hot, cn_df = None, None, None
    if needed_genetic_specs:
        g_genes = {s.gene.upper() for s in needed_genetic_specs.values()}
        f_dam = config.data.files.omics_mutations_damaging.filename
        f_hot = config.data.files.omics_mutations_hotspot.filename
        f_cn = config.data.files.omics_cn.filename
        if f_dam and (raw_dir / f_dam).exists():
            mut_dam = load_omics_gene_matrix(raw_dir / f_dam, genes=g_genes)
        if f_hot and (raw_dir / f_hot).exists():
            mut_hot = load_omics_gene_matrix(raw_dir / f_hot, genes=g_genes)
        if f_cn and (raw_dir / f_cn).exists():
            cn_df = load_omics_gene_matrix(raw_dir / f_cn, genes=g_genes)

    # Prepare subtype model ID lists for Panel A
    def _subtype_ids_for_panel_a() -> list[tuple[str, str, list[str]]]:
        groups: list[tuple[str, str, list[str]]] = [
            ("control", "Control", ctrl_ids),
            ("pan_sarcoma", "Pan-Sarc", pan_ids),
        ]
        if "ewing_sarcoma" in p_subtypes:
            groups.append(("ewing_sarcoma", "Ewing", list(p_subtypes["ewing_sarcoma"].get("model_ids", []))))
        if "osteosarcoma" in p_subtypes:
            groups.append(("osteosarcoma", "Osteo", list(p_subtypes["osteosarcoma"].get("model_ids", []))))
        rms_ids = list(p_subtypes.get("rhabdomyosarcoma", {}).get("model_ids", []))
        if not fusion_cat.empty and rms_ids:
            rmap = dict(zip(fusion_cat["ModelID"].astype(str), fusion_cat["rms_fusion_group"].fillna("").astype(str)))
            fp = [m for m in rms_ids if rmap.get(m) == "FP-RMS"]
            fn = [m for m in rms_ids if rmap.get(m) == "FN-RMS"]
            if len(fp) >= 2:
                groups.append(("fp_rms", "FP-RMS", fp))
            if len(fn) >= 2:
                groups.append(("fn_rms", "FN-RMS", fn))
            if len(fp) < 2 and len(fn) < 2:
                groups.append(("rhabdomyosarcoma", "RMS", rms_ids))
        elif rms_ids:
            groups.append(("rhabdomyosarcoma", "RMS", rms_ids))
        if "liposarcoma" in p_subtypes:
            groups.append(("liposarcoma", "Lipo", list(p_subtypes["liposarcoma"].get("model_ids", []))))
        return groups

    panel_a_defs = _subtype_ids_for_panel_a()

    def _short_group_label(mid: str) -> str:
        dl = disease_map.get(mid, "").lower()
        if "ewing" in dl:
            return "Ewing"
        if "osteo" in dl:
            return "Osteo"
        if "rhabdomyosarcoma" in dl:
            return "RMS"
        return "Other"

    manifest_entries: list[dict[str, Any]] = []
    max_dose = config.statistics.secondary.max_dose_uM

    for rec in records:
        ck = _clean_str(rec.get("compound_key"))
        subtype_groups: list[tuple[str, str, np.ndarray]] = []
        if ck and not prism_df.empty and ck in prism_df.columns:
            for g_slug, g_lbl, g_ids in panel_a_defs:
                present = [m for m in g_ids if m in prism_df.index]
                if not present:
                    continue
                vals = pd.to_numeric(prism_df.loc[present, ck], errors="coerce").to_numpy(dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if len(vals) >= 2:
                    subtype_groups.append((g_slug, g_lbl, vals))

        # Secondary curves for focus subtype (fallback: pan_sarcoma)
        canon_n = canonicalize_match_name(rec["drug_name"])
        s_curves = pd.DataFrame()
        c_curves = pd.DataFrame()
        if not sec_curves.empty:
            sub_c = sec_curves[sec_curves["canon_name"] == canon_n]
            focus_ids = set(p_subtypes.get(rec["focus_subtype"], {}).get("model_ids", [])) or set(pan_ids)
            s_curves = sub_c[sub_c["depmap_id"].isin(focus_ids)]
            rec["sec_curve_label"] = rec["focus_subtype"]
            if s_curves.empty and pan_ids:
                s_curves = sub_c[sub_c["depmap_id"].isin(set(pan_ids))]
                rec["sec_curve_label"] = "pan_sarcoma"
            c_curves = sub_c[sub_c["depmap_id"].isin(set(ctrl_ids))]

        # Panel C biomarker selection
        bm_panel: dict[str, Any] = {"mode": "confounder"}
        if rec.get("biomarker_type") == "genetic" and rec.get("biomarker_name") in needed_genetic_specs and ck and ck in prism_df.columns:
            spec = needed_genetic_specs[rec["biomarker_name"]]
            sarc_ids_c = [m for m in pan_ids if m in prism_df.index]
            st_ser = build_genetic_biomarker_status(
                spec, sarc_ids_c, mut_damaging_df=mut_dam, mut_hotspot_df=mut_hot, cn_df=cn_df, config=config
            )
            y_ser = pd.to_numeric(prism_df.loc[sarc_ids_c, ck], errors="coerce")
            pos_v = y_ser[st_ser == True].dropna().to_numpy(dtype=np.float64)  # noqa: E712
            neg_v = y_ser[st_ser == False].dropna().to_numpy(dtype=np.float64)  # noqa: E712
            if len(pos_v) >= 2 and len(neg_v) >= 2:
                brow = rec.get("biomarker_row") or {}
                bm_panel = {
                    "mode": "genetic",
                    "title": spec.name,
                    "pos_vals": pos_v,
                    "neg_vals": neg_v,
                    "pos_lbl": spec.positive_label,
                    "neg_lbl": spec.negative_label,
                    "mean_diff": brow.get("mean_diff"),
                    "fdr": brow.get("fdr"),
                    "subtype_adj_p": brow.get("subtype_adj_p"),
                }
        elif ck and not expr_df.empty and ck in prism_df.columns:
            moa_l = _clean_str(rec.get("moa")).lower()
            expr_gene = ""
            if rec.get("biomarker_type") == "expression" and str(rec.get("biomarker_name", "")).upper() in expr_df.columns:
                expr_gene = str(rec["biomarker_name"]).upper()
            elif "SLFN11" in expr_df.columns and any(k in moa_l for k in _SLFN11_MOA_KEYWORDS):
                expr_gene = "SLFN11"
            if expr_gene:
                common = [m for m in pan_ids if m in prism_df.index and m in expr_df.index]
                x = pd.to_numeric(expr_df.loc[common, expr_gene], errors="coerce").to_numpy(dtype=np.float64)
                y = pd.to_numeric(prism_df.loc[common, ck], errors="coerce").to_numpy(dtype=np.float64)
                ok = np.isfinite(x) & np.isfinite(y)
                if int(ok.sum()) >= 5:
                    bm_panel = {
                        "mode": "expression",
                        "gene": expr_gene,
                        "x": x[ok],
                        "y": y[ok],
                        "groups": [_short_group_label(m) for m, keep in zip(common, ok) if keep],
                    }

        png_path = dossier_dir / f"dossier_{rec['slug']}.png"
        md_path = dossier_dir / f"dossier_{rec['slug']}.md"
        plot_drug_dossier(
            rec,
            subtype_groups=subtype_groups,
            sec_sarc_curves=s_curves,
            sec_ctrl_curves=c_curves,
            bm_panel=bm_panel,
            config=config,
            out_path=png_path,
        )
        _write_dossier_markdown(rec, md_path, config)

        manifest_entries.append(
            {
                "drug_name": rec["drug_name"],
                "slug": rec["slug"],
                "focus_subtype": rec["focus_subtype"],
                "selection_reasons": rec["selection_reasons"],
                "clinical_phase_norm": _clean_str(rec.get("clinical_phase_norm")),
                "fda_status": _clean_str(rec.get("fda_status")),
                "pmda_status": _clean_str(rec.get("pmda_status")),
                "sec_ic50_label": _fmt_ic50_label(rec.get("sec_ic50_sarcoma_median_uM"), max_dose),
                "pk_ratio_label": _fmt_ratio_label(rec.get("pk_unbound_cmax_to_ic50_ratio"), rec.get("pk_ic50_bound_type")),
                "pk_tier_label": _fmt_pk_tier(rec.get("pk_feasibility_tier"), rec.get("pk_notes")),
                "confounder_status": _clean_str(rec.get("confounder_status")) or "Not Evaluated",
                "md_file": md_path.name,
                "png_file": png_path.name,
            }
        )

    # Remove stale dossier_*.md / dossier_*.png files not in the current manifest
    expected_files = {e["md_file"] for e in manifest_entries} | {e["png_file"] for e in manifest_entries}
    for pattern in ("dossier_*.md", "dossier_*.png"):
        for old_p in dossier_dir.glob(pattern):
            if old_p.name not in expected_files:
                old_p.unlink()

    # Write results/dossiers/index.md
    idx_lines = [
        "# 臨床1ページ薬剤ドシエ一覧",
        "",
        f"自動選定された上位候補 **{len(manifest_entries)} 剤** の1ページ視覚ドシエです。",
        "",
        "| 薬剤名 | 主要対象 | 選定根拠 | 臨床相 | FDA/PMDA | Sec IC50 | 遊離Cmax/IC50 | PK実現性 | 交絡耐性 | ファイル |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for e in manifest_entries:
        idx_lines.append(
            f"| {e['drug_name']} | `{e['focus_subtype']}` | {' / '.join(e['selection_reasons'])} | "
            f"{e['clinical_phase_norm'] or '－'} | {e['fda_status'] or '－'}/{e['pmda_status'] or '－'} | "
            f"{e['sec_ic50_label']} | {e['pk_ratio_label']} | {e['pk_tier_label']} | "
            f"{e['confounder_status']} | [MD]({e['md_file']}) / [PNG]({e['png_file']}) |"
        )
    idx_lines.append("")
    (dossier_dir / "index.md").write_text("\n".join(idx_lines), encoding="utf-8")

    audit = {
        "enabled": True,
        "n_dossiers": len(manifest_entries),
        "index_file": "dossiers/index.md",
        "dossiers": manifest_entries,
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Dossier generation complete: %d candidate dossiers in %s.", len(manifest_entries), dossier_dir)
    return audit
