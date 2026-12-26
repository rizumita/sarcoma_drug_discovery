"""Step 5: Visualization, clinical-ready Markdown report, and provenance metadata."""

from __future__ import annotations

import json
import logging
import math
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sarcoma_drug_discovery.analyze_drugs import FDR_FLOOR
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.fetch_data import compute_sha256
from sarcoma_drug_discovery.preprocess import normalize_drug_name

logger = logging.getLogger(__name__)


def _neg_log10_fdr(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").fillna(1.0).clip(lower=FDR_FLOOR, upper=1.0)
    return -np.log10(vals)


def _safe_save_empty_plot(out_path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="#555555")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_drug_volcano(
    df: pd.DataFrame,
    out_path: Path,
    *,
    subtype_label: str,
    fdr_threshold: float,
    effect_threshold: float,
    max_labels: int = 12,
) -> None:
    """Plot PRISM drug volcano highlighting Tier 1 / 2a / 2b approved drugs."""
    title = f"Drug Sensitivity Volcano — {subtype_label}"
    if df.empty:
        _safe_save_empty_plot(out_path, title, "No drug candidates passed sample-size filters.")
        return

    plot_df = df.copy()
    plot_df["_x"] = pd.to_numeric(plot_df["mean_diff"], errors="coerce")
    plot_df["_y"] = _neg_log10_fdr(plot_df["fdr"])
    plot_df = plot_df.dropna(subset=["_x", "_y"])
    if plot_df.empty:
        _safe_save_empty_plot(out_path, title, "No finite drug statistics available.")
        return

    fig, ax = plt.subplots(figsize=(8.5, 6))
    tier_styles = [
        ("Unranked", "#b0b0b0", 18, 0.45, "Other / Non-sig"),
        ("Tier 4", "#8c9eff", 26, 0.70, "Tier 4 (Phase 1 / Preclinical)"),
        ("Tier 3", "#f5a623", 36, 0.85, "Tier 3 (Phase 2 / 3)"),
        ("Tier 2b", "#2ca02c", 48, 0.90, "Tier 2b (Approved - Other)"),
        ("Tier 2a", "#1f77b4", 58, 0.95, "Tier 2a (Approved - PMDA / Oncology)"),
        ("Tier 1", "#d62728", 76, 1.00, "Tier 1 (Approved + Target Match)"),
    ]
    for tier, color, size, alpha, label in tier_styles:
        sub = plot_df[plot_df["tier"] == tier]
        if sub.empty:
            continue
        ax.scatter(
            sub["_x"],
            sub["_y"],
            c=color,
            s=size,
            alpha=alpha,
            edgecolors="white" if tier != "Unranked" else "none",
            linewidths=0.4,
            label=f"{label} (n={len(sub)})",
        )

    ax.axhline(-np.log10(max(fdr_threshold, FDR_FLOOR)), color="#666666", ls="--", lw=0.9)
    ax.axvline(effect_threshold, color="#666666", ls="--", lw=0.9)

    # Annotate top approved hits first, then Tier 3.
    label_candidates = plot_df[plot_df["tier"].isin(["Tier 1", "Tier 2a", "Tier 2b", "Tier 3"])].head(
        max_labels
    )
    for _, row in label_candidates.iterrows():
        ax.annotate(
            str(row.get("drug_name", "")),
            xy=(row["_x"], row["_y"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            color="#222222",
        )

    ax.set_xlabel("Mean Difference (Sarcoma - Control) [lower = more sensitive]")
    ax.set_ylabel("-log10(FDR) [clipped at 1e-300]")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_target_volcano(
    df: pd.DataFrame,
    out_path: Path,
    *,
    subtype_label: str,
    fdr_threshold: float,
    effect_threshold: float,
    max_labels: int = 12,
) -> None:
    """Plot CRISPR target gene volcano highlighting priority sarcoma vulnerabilities."""
    title = f"CRISPR Target Volcano — {subtype_label}"
    if df.empty:
        _safe_save_empty_plot(out_path, title, "No genes passed sample-size filters.")
        return

    plot_df = df.copy()
    plot_df["_x"] = pd.to_numeric(plot_df["mean_diff"], errors="coerce")
    plot_df["_y"] = _neg_log10_fdr(plot_df["fdr"])
    plot_df = plot_df.dropna(subset=["_x", "_y"])
    if plot_df.empty:
        _safe_save_empty_plot(out_path, title, "No finite target statistics available.")
        return

    fig, ax = plt.subplots(figsize=(8.5, 6))
    is_pri = plot_df["is_priority_target"].astype(bool)
    non_pri = plot_df[~is_pri]
    pri = plot_df[is_pri]

    if not non_pri.empty:
        ax.scatter(non_pri["_x"], non_pri["_y"], c="#b0b0b0", s=18, alpha=0.45, label=f"Other (n={len(non_pri)})")
    if not pri.empty:
        ax.scatter(
            pri["_x"],
            pri["_y"],
            c="#d62728",
            s=52,
            alpha=0.95,
            edgecolors="white",
            linewidths=0.4,
            label=f"Priority Target (n={len(pri)})",
        )

    ax.axhline(-np.log10(max(fdr_threshold, FDR_FLOOR)), color="#666666", ls="--", lw=0.9)
    ax.axvline(effect_threshold, color="#666666", ls="--", lw=0.9)

    for _, row in pri.head(max_labels).iterrows():
        ax.annotate(
            str(row.get("gene_symbol", "")),
            xy=(row["_x"], row["_y"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            color="#222222",
        )

    ax.set_xlabel("Mean Difference (Sarcoma - Control) [lower = more lethal]")
    ax.set_ylabel("-log10(FDR) [clipped at 1e-300]")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_subtype_heatmap(
    subtype_dfs: dict[str, pd.DataFrame],
    *,
    key_col: str,
    label_col: str,
    priority_mask_fn: Any,
    top_n: int,
    out_path: Path,
    title: str,
) -> None:
    """Plot mean_diff heatmap across subtypes for top N genes or approved drugs."""
    if not subtype_dfs:
        _safe_save_empty_plot(out_path, title, "No subtype data available.")
        return

    # Select top items from pan_sarcoma if present, otherwise union across subtypes.
    primary_df = subtype_dfs.get("pan_sarcoma")
    selected_keys: list[str] = []
    key_to_label: dict[str, str] = {}

    if primary_df is not None and not primary_df.empty:
        sel = primary_df[priority_mask_fn(primary_df)].head(top_n)
        for _, row in sel.iterrows():
            k = str(row[key_col])
            if k not in key_to_label:
                selected_keys.append(k)
                key_to_label[k] = str(row[label_col])

    if not selected_keys:
        # Fallback: take top items across all subtypes by FDR / mean_diff.
        combined = pd.concat([d for d in subtype_dfs.values() if not d.empty], ignore_index=True) if any(
            not d.empty for d in subtype_dfs.values()
        ) else pd.DataFrame()
        if combined.empty:
            _safe_save_empty_plot(out_path, title, "No significant candidates available for heatmap.")
            return
        sel = combined[priority_mask_fn(combined)].head(top_n)
        if sel.empty:
            _safe_save_empty_plot(out_path, title, "No significant candidates (0 hits).")
            return
        for _, row in sel.iterrows():
            k = str(row[key_col])
            if k not in key_to_label:
                selected_keys.append(k)
                key_to_label[k] = str(row[label_col])

    cols = sorted(subtype_dfs.keys(), key=lambda s: (0 if s == "pan_sarcoma" else 1, s))
    mat = pd.DataFrame(index=[key_to_label[k] for k in selected_keys], columns=cols, dtype=float)
    for slug in cols:
        df = subtype_dfs[slug]
        if df.empty:
            continue
        lookup = df.drop_duplicates(subset=[key_col]).set_index(key_col)["mean_diff"]
        for k in selected_keys:
            if k in lookup.index:
                mat.loc[key_to_label[k], slug] = float(lookup.loc[k])

    if mat.isna().all().all():
        _safe_save_empty_plot(out_path, title, "No numeric values available for heatmap.")
        return

    fig_h = max(4.0, 0.35 * len(mat) + 2.0)
    fig_w = max(6.5, 1.4 * len(cols) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        mat,
        cmap="RdBu_r",
        center=0.0,
        annot=len(mat) <= 25 and len(cols) <= 8,
        fmt=".2f",
        linewidths=0.4,
        cbar_kws={"label": "Mean Diff (Sarcoma - Control)"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Subtype")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelrotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt_float(val: object, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(v):
        return str(v)
    if abs(v) < 0.001 and v != 0.0:
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def _md_escape(text: object) -> str:
    s = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
    if s.lower() == "nan":
        s = ""
    return s.replace("|", "\\|").replace("\n", " ").strip()


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _format_approval_cell(row: pd.Series, status_col: str, bool_col: str) -> str:
    if status_col in row.index and pd.notna(row.get(status_col)):
        st = str(row.get(status_col)).strip().lower()
        if st == "approved":
            return "○"
        if st == "not_approved":
            return "×"
        if st == "unchecked":
            return "未照合"
    return "○" if bool(row.get(bool_col, False)) else "未照合"


def _format_indication(val: object, *, max_items: int = 3) -> str:
    text = "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val).strip()
    if not text or text.lower() == "nan":
        return ""
    normalized = text.replace("|", ", ")
    parts = [p.strip() for p in normalized.split(",") if p.strip()]
    if len(parts) > max_items:
        shown = ", ".join(parts[:max_items])
        return _md_escape(f"{shown} 他{len(parts) - max_items}件")
    return _md_escape(", ".join(parts))


def _fmt_ic50(val: object, min_dose_uM: float = 0.00061, max_dose_uM: float = 10.0) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "未測定"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "未測定"
    if not np.isfinite(v):
        return "未測定"
    if v >= max_dose_uM:
        return f">{max_dose_uM:g}"
    if v <= min_dose_uM:
        return f"<={min_dose_uM:.4f}"
    if v < 0.01:
        return f"{v:.3f}"
    return f"{v:.2f}"


def _fmt_unbound_cmax(val: object, is_upper_bound: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(v):
        return "NA"
    prefix = "<=" if is_upper_bound else ""
    if v < 0.01 and v > 0.0:
        return f"{prefix}{v:.4f}"
    if v < 1.0:
        return f"{prefix}{v:.3f}"
    return f"{prefix}{v:.2f}"


def _fmt_cmax_ratio(val: object, bound_type: object = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "－"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "－"
    if not np.isfinite(v):
        return "－"
    bt = str(bound_type or "").strip()
    if bt == "right_censored_upper_bound":
        prefix = "<"
    elif bt == "fu_upper_bound":
        prefix = "<="
    elif bt == "left_censored_lower_bound":
        prefix = ">="
    else:
        prefix = ""
    if v > 0.0 and v < 0.001:
        return f"{prefix}{v:.1e}x"
    if v < 0.01 and v > 0.0:
        return f"{prefix}{v:.3f}x"
    if v < 1.0:
        return f"{prefix}{v:.2f}x"
    return f"{prefix}{v:.1f}x"


def _fmt_pk_tier_display(tier: object, notes: object = "") -> str:
    t_str = _md_escape(tier)
    n_low = str(notes or "").lower()
    if t_str.startswith("Reachable") and ("lonsurf" in n_low or "配合前提" in n_low):
        if t_str.endswith(")"):
            return t_str[:-1] + "; 要Lonsurf配合)"
        return f"{t_str} (要Lonsurf配合)"
    return t_str


def _build_drug_table(df: pd.DataFrame) -> str:
    has_sec = "sec_ic50_sarcoma_median_uM" in df.columns
    has_pk = "pk_unbound_cmax_uM" in df.columns
    has_conf = "confounder_status" in df.columns
    headers = [
        "薬剤名",
        "Tier",
        "転用区分",
        "FDA",
        "PMDA",
        "適応症",
        "標的遺伝子",
        "一致標的",
        "総標的数",
        "MoA",
        "方向性整合",
        "非全身性警告",
        "mean_diff",
        "Cohen's d",
        "FDR",
    ]
    if has_sec:
        headers.extend(["Sec AUC差", "Sec IC50(µM)", "IC50選択性", "Sec R²", "用量反応検証"])
    if has_pk:
        headers.extend(["遊離Cmax(µM)", "Cmax/IC50", "PK実現性"])
    if has_conf:
        headers.extend(["技術補正p", "全補正p", "交絡耐性"])
    rows: list[list[str]] = []
    for _, r in df.iterrows():
        app_ind = r.get("approved_indications")
        raw_ind = r.get("indication")
        ind = (
            str(app_ind).strip()
            if pd.notna(app_ind) and str(app_ind).strip()
            else (str(raw_ind).strip() if pd.notna(raw_ind) and str(raw_ind).strip() else "")
        )
        row_cells = [
            _md_escape(r.get("drug_name", "")),
            _md_escape(r.get("tier", "")),
            _md_escape(r.get("clinical_repurposing_status", "")),
            _format_approval_cell(r, "fda_status", "fda_approved"),
            _format_approval_cell(r, "pmda_status", "pmda_approved"),
            _format_indication(ind),
            _md_escape(r.get("target", "")),
            _md_escape(r.get("matched_targets", "")),
            str(int(r.get("n_targets", 0))) if pd.notna(r.get("n_targets")) else "0",
            _md_escape(r.get("moa", "")),
            _md_escape(r.get("moa_direction_status", "")),
            "⚠" if bool(r.get("is_topical_or_non_systemic", False)) else "－",
            _fmt_float(r.get("mean_diff")),
            _fmt_float(r.get("cohens_d")),
            _fmt_float(r.get("fdr")),
        ]
        if has_sec:
            if pd.isna(r.get("sec_n_sarcoma")):
                row_cells.extend(["未測定", "未測定", "－", "－", "未測定"])
            else:
                val_flag = r.get("sec_validated")
                val_str = "✓" if (pd.notna(val_flag) and bool(val_flag)) else "－"
                fold_v = r.get("sec_ic50_fold_selectivity")
                fold_str = f"{float(fold_v):.1f}x" if pd.notna(fold_v) and np.isfinite(float(fold_v)) else "－"
                row_cells.extend(
                    [
                        _fmt_float(r.get("sec_auc_diff")),
                        _fmt_ic50(r.get("sec_ic50_sarcoma_median_uM")),
                        fold_str,
                        _fmt_float(r.get("sec_sarcoma_median_r2"), digits=2),
                        val_str,
                    ]
                )
        if has_pk:
            is_upper = bool(r.get("pk_is_fu_upper_bound", False)) if pd.notna(r.get("pk_is_fu_upper_bound")) else False
            row_cells.extend(
                [
                    _fmt_unbound_cmax(r.get("pk_unbound_cmax_uM"), is_upper_bound=is_upper),
                    _fmt_cmax_ratio(r.get("pk_unbound_cmax_to_ic50_ratio"), r.get("pk_ic50_bound_type")),
                    _fmt_pk_tier_display(r.get("pk_feasibility_tier", ""), r.get("pk_notes", "")),
                ]
            )
        if has_conf:
            row_cells.extend(
                [
                    _fmt_float(r.get("tech_adj_p")),
                    _fmt_float(r.get("full_adj_p")),
                    _md_escape(r.get("confounder_status", "")),
                ]
            )
        rows.append(row_cells)
    return _markdown_table(headers, rows)


_PK_TIER_ORDER = {
    "Reachable": 0,
    "Borderline": 1,
    "Unlikely": 2,
    "Inactive": 3,
    "IC50 Unmeasured": 4,
    "PK Incomplete": 5,
    "Unmatched": 6,
}


def _pk_sort_rank(tier_str: object) -> int:
    s = str(tier_str or "").strip()
    for prefix, rank in _PK_TIER_ORDER.items():
        if s.startswith(prefix):
            return rank
    return 9


def _collect_pk_priority_rows(
    approved_dfs: dict[str, pd.DataFrame],
    sec_summary_dfs: dict[str, pd.DataFrame],
    bm_expr_df: pd.DataFrame,
    bm_gen_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Collect deduplicated PK-matched priority candidates across Primary, Secondary FDR, and Biomarker hits."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(label: str, r: pd.Series) -> None:
        if "pk_feasibility_tier" not in r.index:
            return
        tier = str(r.get("pk_feasibility_tier", "") or "").strip()
        if not tier or tier == "Unmatched":
            return
        dname = str(r.get("drug_name", "") or "").strip()
        key = (dname.lower(), label)
        if not dname or key in seen:
            return
        seen.add(key)
        rows.append(
            {
                "context": label,
                "drug_name": dname,
                "pk_dose_regimen": r.get("pk_dose_regimen", ""),
                "pk_route": r.get("pk_route", ""),
                "pk_total_cmax_uM": r.get("pk_total_cmax_uM", np.nan),
                "pk_ppb_raw": r.get("pk_ppb_raw", ""),
                "pk_unbound_cmax_uM": r.get("pk_unbound_cmax_uM", np.nan),
                "pk_is_fu_upper_bound": r.get("pk_is_fu_upper_bound", False),
                "sec_ic50_sarcoma_median_uM": r.get("sec_ic50_sarcoma_median_uM", np.nan),
                "pk_unbound_cmax_to_ic50_ratio": r.get("pk_unbound_cmax_to_ic50_ratio", np.nan),
                "pk_ic50_bound_type": r.get("pk_ic50_bound_type", ""),
                "pk_feasibility_tier": tier,
                "pk_source": r.get("pk_source", ""),
                "pk_notes": r.get("pk_notes", ""),
            }
        )

    for slug in sorted(approved_dfs.keys(), key=lambda x: (0 if x == "pan_sarcoma" else 1, x)):
        df = approved_dfs[slug]
        if df.empty or "pk_feasibility_tier" not in df.columns:
            continue
        for _, r in df.iterrows():
            _add(f"Primary({slug})", r)

    for slug in sorted(sec_summary_dfs.keys(), key=lambda x: (0 if x == "pan_sarcoma" else 1, x)):
        df = sec_summary_dfs[slug]
        if df.empty or "pk_feasibility_tier" not in df.columns or "sec_fdr_validated" not in df.columns:
            continue
        sub = df[df["sec_fdr_validated"].fillna(False).astype(bool)]
        for _, r in sub.iterrows():
            _add(f"SecFDR({slug})", r)

    if not bm_gen_df.empty and "is_significant_hit" in bm_gen_df.columns and "pk_feasibility_tier" in bm_gen_df.columns:
        for _, r in bm_gen_df[bm_gen_df["is_significant_hit"].fillna(False).astype(bool)].iterrows():
            _add(f"BM({r.get('biomarker_name', '')})", r)

    if not bm_expr_df.empty and "is_significant_hit" in bm_expr_df.columns and "pk_feasibility_tier" in bm_expr_df.columns:
        for _, r in bm_expr_df[bm_expr_df["is_significant_hit"].fillna(False).astype(bool)].iterrows():
            _add(f"BM({r.get('biomarker_gene', '')})", r)

    rows.sort(
        key=lambda x: (
            _pk_sort_rank(x["pk_feasibility_tier"]),
            -(
                float(x["pk_unbound_cmax_to_ic50_ratio"])
                if pd.notna(x["pk_unbound_cmax_to_ic50_ratio"])
                and np.isfinite(float(x["pk_unbound_cmax_to_ic50_ratio"]))
                else -1.0
            ),
            x["drug_name"].lower(),
            x["context"],
        )
    )
    return rows


def plot_pk_feasibility(
    approved_dfs: dict[str, pd.DataFrame],
    sec_summary_dfs: dict[str, pd.DataFrame],
    out_path: Path,
    *,
    reachable_ratio_min: float = 1.0,
    borderline_ratio_min: float = 0.25,
    max_dose_uM: float = 10.0,
) -> None:
    """Plot log-log scatter of Secondary IC50 vs human clinical unbound Cmax."""
    title = "Clinical PK Feasibility: Unbound Cmax vs Secondary IC50"
    pts: dict[str, dict[str, Any]] = {}
    seen_ic50s: dict[str, set[float]] = {}

    def _collect(df: pd.DataFrame, slug: str, source_group: str) -> None:
        if df.empty or "pk_unbound_cmax_uM" not in df.columns or "sec_ic50_sarcoma_median_uM" not in df.columns:
            return
        slug_short = slug.replace("_sarcoma", "")
        for _, r in df.iterrows():
            cmax = pd.to_numeric(r.get("pk_unbound_cmax_uM"), errors="coerce")
            ic50 = pd.to_numeric(r.get("sec_ic50_sarcoma_median_uM"), errors="coerce")
            if not (np.isfinite(cmax) and cmax > 0 and np.isfinite(ic50) and ic50 > 0):
                continue
            name = str(r.get("drug_name", "") or "").strip()
            key = name.lower()
            seen_ic50s.setdefault(key, set()).add(round(float(ic50), 4))
            prev = pts.get(key)
            if prev is None or float(ic50) < prev["ic50"]:
                pts[key] = {
                    "key": key,
                    "name": name,
                    "slug_short": slug_short,
                    "ic50": float(ic50),
                    "cmax": float(cmax),
                    "tier": str(r.get("pk_feasibility_tier", "") or ""),
                    "group": source_group,
                }

    for slug, df in approved_dfs.items():
        _collect(df, slug, "Primary")
    for slug, df in sec_summary_dfs.items():
        if not df.empty and "sec_fdr_validated" in df.columns:
            _collect(df[df["sec_fdr_validated"].fillna(False).astype(bool)], slug, "SecFDR")

    if not pts:
        _safe_save_empty_plot(out_path, title, "No candidates with both finite unbound Cmax and Secondary IC50.")
        return

    items = sorted(pts.values(), key=lambda x: (x["ic50"], x["cmax"], x["name"].lower()))
    xs = np.array([d["ic50"] for d in items], dtype=float)
    ys = np.array([d["cmax"] for d in items], dtype=float)

    lo_x = max(min(xs.min() * 0.4, 0.0005), 1e-4)
    hi_x = max(xs.max() * 2.2, max_dose_uM * 2.0)
    lo_y = max(min(ys.min() * 0.4, lo_x), 5e-5)
    hi_y = max(ys.max() * 3.0, hi_x * 0.5)

    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    grid = np.logspace(np.log10(lo_x), np.log10(hi_x), 200)
    ax.plot(grid, grid * reachable_ratio_min, ls="--", lw=1.2, color="#2ca02c", label=f"Unbound Cmax / IC50 = {reachable_ratio_min:g}x (Reachable)")
    ax.plot(grid, grid * borderline_ratio_min, ls=":", lw=1.2, color="#f5a623", label=f"Unbound Cmax / IC50 = {borderline_ratio_min:g}x (Borderline)")
    ax.axvline(max_dose_uM, ls="-.", lw=0.9, color="#888888", label=f"Secondary max dose ({max_dose_uM:g} µM)")

    color_map = {
        "Reachable": "#2ca02c",
        "Borderline": "#f5a623",
        "Inactive": "#7f7f7f",
        "Unlikely": "#d62728",
    }
    plotted_cats: set[str] = set()
    placed_log: list[tuple[float, float]] = []
    offset_cycle = [(5, 5), (5, -11), (-6, 7), (6, -15)]
    for d in items:
        cat = next((k for k in color_map if d["tier"].startswith(k)), "Unlikely")
        lbl = cat if cat not in plotted_cats else None
        plotted_cats.add(cat)
        ax.scatter(d["ic50"], d["cmax"], c=color_map[cat], s=68, edgecolors="white", linewidths=0.5, zorder=4, label=lbl)

        lx, ly = float(np.log10(d["ic50"])), float(np.log10(d["cmax"]))
        n_close = sum(1 for px, py in placed_log if abs(lx - px) < 0.30 and abs(ly - py) < 0.25)
        ox, oy = offset_cycle[n_close % len(offset_cycle)]
        ha = "right" if ox < 0 else "left"
        placed_log.append((lx, ly))

        disp_name = (
            f"{d['name']} ({d['slug_short']})"
            if len(seen_ic50s.get(d["key"], set())) > 1
            else d["name"]
        )
        ax.annotate(
            disp_name,
            xy=(d["ic50"], d["cmax"]),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.5,
            color="#222222",
            ha=ha,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(lo_y, hi_y)
    ax.set_xlabel("PRISM Secondary Median IC50 (µM, sarcoma)")
    ax.set_ylabel("Human Clinical Unbound Cmax (µM)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.grid(True, which="major", ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_pk_report_section(
    pk_audit: dict[str, Any],
    approved_dfs: dict[str, pd.DataFrame],
    sec_summary_dfs: dict[str, pd.DataFrame],
    bm_expr_df: pd.DataFrame,
    bm_gen_df: pd.DataFrame,
) -> list[str]:
    if not pk_audit:
        return []
    pk_rows_data = _collect_pk_priority_rows(approved_dfs, sec_summary_dfs, bm_expr_df, bm_gen_df)
    if not pk_rows_data:
        return []

    table_rows: list[list[str]] = []
    for d in pk_rows_data:
        dose = _md_escape(d["pk_dose_regimen"])
        route = _md_escape(d["pk_route"])
        dose_route = f"{dose} ({route})" if (dose and route) else (dose or route or "－")
        is_upper = bool(d["pk_is_fu_upper_bound"]) if pd.notna(d["pk_is_fu_upper_bound"]) else False
        src = _md_escape(d["pk_source"])
        note = _md_escape(d["pk_notes"])
        src_note = f"{src}; {note}" if (src and note) else (src or note or "－")
        table_rows.append(
            [
                _md_escape(d["context"]),
                _md_escape(d["drug_name"]),
                dose_route,
                _fmt_unbound_cmax(d["pk_total_cmax_uM"], is_upper_bound=False),
                _md_escape(d["pk_ppb_raw"]) or "－",
                _fmt_unbound_cmax(d["pk_unbound_cmax_uM"], is_upper_bound=is_upper),
                _fmt_ic50(d["sec_ic50_sarcoma_median_uM"]),
                _fmt_cmax_ratio(d["pk_unbound_cmax_to_ic50_ratio"], d["pk_ic50_bound_type"]),
                _fmt_pk_tier_display(d["pk_feasibility_tier"], d["pk_notes"]),
                src_note,
            ]
        )

    r_min = pk_audit.get("reachable_ratio_min", 1.0)
    b_min = pk_audit.get("borderline_ratio_min", 0.25)
    return [
        "",
        "### 臨床到達濃度（unbound Cmax）& PK 実現性評価サマリー",
        "",
        _markdown_table(
            ["枠/サブタイプ", "薬剤名", "投与量・経路", "総Cmax(µM)", "PPB", "遊離Cmax(µM)", "Sec IC50(µM)", "遊離Cmax/IC50", "PK実現性", "出典・注記"],
            table_rows,
        ),
        "",
        (
            f"> **PK 実現性区分の注記**: `遊離Cmax / Sec IC50 >= {r_min:g}x` を **Reachable**、"
            f"`{b_min:g}-{r_min:g}x` を **Borderline**、`< {b_min:g}x` を **Unlikely** としています。"
            "PPB が `>95%` / `>99%` 等の下限表記の薬剤は `<=` 付きの上限推定値（`Upper Bound`）として保守的に扱い、"
            "`Sec IC50 > 10 µM`（右打ち切り）の薬剤は比率にかかわらず `Inactive in Secondary (>10 uM)` としています。"
            "また、本評価はピーク濃度（Cmax）ベースであり、半減期（t1/2）・AUC・腫瘍内集積・併用時の曝露時間は別途検討が必要です。"
        ),
        "",
    ]


def _build_target_table(df: pd.DataFrame) -> str:
    has_expr = "expr_sarcoma_median_log2tpm" in df.columns
    has_conf = "confounder_status" in df.columns
    headers = [
        "遺伝子",
        "肉腫平均",
        "対照平均",
        "mean_diff",
        "median_diff",
        "Cohen's d",
        "FDR",
        "MWU FDR",
        "依存株数",
        "依存割合",
        "優先標的",
    ]
    if has_expr:
        headers.extend(["肉腫log2TPM", "発現差", "発現検証"])
    if has_conf:
        headers.extend(["技術補正p", "全補正p", "交絡耐性"])
    rows: list[list[str]] = []
    for _, r in df.iterrows():
        cells = [
            _md_escape(r.get("gene_symbol", "")),
            _fmt_float(r.get("sarcoma_mean")),
            _fmt_float(r.get("control_mean")),
            _fmt_float(r.get("mean_diff")),
            _fmt_float(r.get("median_diff")),
            _fmt_float(r.get("cohens_d")),
            _fmt_float(r.get("fdr")),
            _fmt_float(r.get("mwu_fdr")),
            str(int(r.get("n_dependent", 0))) if pd.notna(r.get("n_dependent")) else "0",
            _fmt_float(r.get("fraction_dependent"), digits=2),
            "○" if bool(r.get("is_priority_target", False)) else "－",
        ]
        if has_expr:
            st = str(r.get("expr_validation_status", "") or "").strip()
            if st == "expressed":
                st_str = "✓"
            elif st == "low_or_unexpressed":
                st_str = "⚠低発現"
            else:
                st_str = "未測定"
            cells.extend(
                [
                    _fmt_float(r.get("expr_sarcoma_median_log2tpm"), digits=2) if st != "unmeasured" else "未測定",
                    _fmt_float(r.get("expr_mean_diff_log2tpm"), digits=2) if st != "unmeasured" else "－",
                    st_str,
                ]
            )
        if has_conf:
            cells.extend(
                [
                    _fmt_float(r.get("tech_adj_p")),
                    _fmt_float(r.get("full_adj_p")),
                    _md_escape(r.get("confounder_status", "")),
                ]
            )
        rows.append(cells)
    return _markdown_table(headers, rows)


def _fmt_cov_mean_sd(entry: dict[str, Any]) -> str:
    m = entry.get("prolif_mean")
    sd = entry.get("prolif_sd")
    if m is None:
        return "未測定"
    if sd is None:
        return f"{m:+.2f}"
    return f"{m:+.2f} ± {sd:.2f}"


def _build_confounder_report_section(
    confounder_audit: dict[str, Any],
    target_dfs: dict[str, pd.DataFrame],
    approved_dfs: dict[str, pd.DataFrame],
    config: PipelineConfig,
) -> list[str]:
    if not confounder_audit:
        return []

    lines: list[str] = [
        "",
        "### 交絡因子調整・感度分析サマリー（HC3 ロバスト OLS）",
        "",
    ]

    # Table 1: Covariate balance summary
    bal = confounder_audit.get("covariate_balance", {})
    bal_rows: list[list[str]] = []
    for mod in ("crispr", "prism"):
        mod_bal = bal.get(mod, {})
        for grp in ("control", "pan_sarcoma", "ewing_sarcoma"):
            info = mod_bal.get(grp)
            if not info:
                continue
            pct_ped = f"{info['pct_pediatric']:.1f}%" if info.get("pct_pediatric") is not None else "－"
            pct_non = f"{info['pct_non_adherent']:.1f}%" if info.get("pct_non_adherent") is not None else "－"
            n_tot = info.get("n", 0)
            n_pr = info.get("n_with_prolif")
            n_disp = f"{n_tot} ({n_pr})" if n_pr is not None else str(n_tot)
            bal_rows.append(
                [
                    mod.upper(),
                    grp,
                    n_disp,
                    _fmt_cov_mean_sd(info),
                    pct_ped,
                    pct_non,
                ]
            )
    if bal_rows:
        lines.extend(
            [
                "#### 共変量バランス（増殖スコア・小児割合・非接着割合）",
                "",
                _markdown_table(
                    ["モダリティ", "群", "n (増殖n)", "増殖スコア平均±SD", "小児割合", "非接着割合"],
                    bal_rows,
                ),
                "",
            ]
        )

    def _fmt_n_pair(r: pd.Series) -> str:
        adj_n = int(r["adj_n_sarcoma"]) if pd.notna(r.get("adj_n_sarcoma")) else 0
        adh_n = int(r["adherent_n_sarcoma"]) if pd.notna(r.get("adherent_n_sarcoma")) else 0
        return f"{adj_n} ({adh_n})"

    # Table 2: Robustness of all Primary approved drugs & all CRISPR priority targets
    rob_rows: list[list[str]] = []
    for slug in sorted(approved_dfs.keys(), key=lambda x: (0 if x == "pan_sarcoma" else 1, x)):
        df = approved_dfs[slug]
        if df.empty or "confounder_status" not in df.columns:
            continue
        for _, r in df.iterrows():
            rob_rows.append(
                [
                    "承認薬",
                    slug,
                    _md_escape(r.get("drug_name", "")),
                    _fmt_n_pair(r),
                    _fmt_float(r.get("mean_diff")),
                    _fmt_float(r.get("tech_adj_beta")),
                    _fmt_float(r.get("tech_adj_p")),
                    _fmt_float(r.get("full_adj_beta")),
                    _fmt_float(r.get("full_adj_p")),
                    _fmt_float(r.get("full_adj_fdr")),
                    _fmt_float(r.get("adherent_mean_diff")),
                    _md_escape(r.get("confounder_status", "")),
                ]
            )

    for slug in sorted(target_dfs.keys(), key=lambda x: (0 if x == "pan_sarcoma" else 1, x)):
        df = target_dfs[slug]
        if df.empty or "confounder_status" not in df.columns or "is_priority_target" not in df.columns:
            continue
        pri = df[df["is_priority_target"].fillna(False).astype(bool)]
        for _, r in pri.iterrows():
            rob_rows.append(
                [
                    "優先標的",
                    slug,
                    _md_escape(r.get("gene_symbol", "")),
                    _fmt_n_pair(r),
                    _fmt_float(r.get("mean_diff")),
                    _fmt_float(r.get("tech_adj_beta")),
                    _fmt_float(r.get("tech_adj_p")),
                    _fmt_float(r.get("full_adj_beta")),
                    _fmt_float(r.get("full_adj_p")),
                    _fmt_float(r.get("full_adj_fdr")),
                    _fmt_float(r.get("adherent_mean_diff")),
                    _md_escape(r.get("confounder_status", "")),
                ]
            )

    if rob_rows:
        lines.extend(
            [
                "#### Primary 承認薬・CRISPR 優先標的の交絡耐性",
                "",
                _markdown_table(
                    ["種別", "サブタイプ", "薬剤/遺伝子", "補正n (接着n)", "未補正diff", "技術補正β", "技術補正p", "全補正β", "全補正p", "全補正FDR", "接着株diff", "交絡耐性"],
                    rob_rows,
                ),
                "",
            ]
        )

    rp = confounder_audit.get("robust_p_threshold", 0.05)
    n_pg = confounder_audit.get("n_proliferation_genes_used", 0)
    lines.extend(
        [
            (
                f"> **交絡調整モデルの注記**: 不均一分散に頑健な HC3 標準誤差を用いた OLS により、"
                f"**技術補正モデル（`tech_adj`）** は `GrowthPattern` + 増殖スコア（{n_pg} 細胞周期遺伝子の z-score 平均）、"
                "**全補正モデル（`full_adj`）** はさらに `AgeCategory` + `Sex` を調整しています。"
                f"両モデルとも負方向かつ `full_adj_fdr < {config.statistics.fdr_threshold}` なら **`Robust (Full-Adj FDR)`**、"
                f"名目 `full_adj_p < {rp}` のみなら **`Robust (Full-Adj Nominal)`**、"
                "技術補正のみ通過し年齢層等と共分散を共有する場合は **`Tech-Robust / Age-Shared`**、"
                "未補正で有意だったにもかかわらず技術補正で消失した場合は **`Confounded (Growth/Prolif)`**、"
                "元々未補正で非有意な背景特徴量は **`Not Significant (Unadjusted)`** と分類しています。"
                "RNA-seq 欠損株は増殖スコア付き回帰から除外されるため、`補正n` が元コホート `n` より小さくなる場合があります"
                "（特に `ewing_sarcoma` CRISPR 等）。また、増殖スコアに含まれる遺伝子（`TOP2A`, `TYMS`, `AURKA` 等）を標的とする薬剤では軽微な過剰補正バイアスが生じ得ます。"
            ),
            "",
        ]
    )
    return lines


def plot_fusion_rms_stratification(
    catalog_df: pd.DataFrame,
    rms_crispr_df: pd.DataFrame,
    out_path: Path,
    *,
    spotlight_genes: list[str] | None = None,
) -> None:
    """Create 2-panel plot: sarcoma fusion landscape & RMS spotlight CRISPR dependencies."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left panel: stacked horizontal bar of primary fusion class by disease
    ax_l = axes[0]
    if catalog_df is not None and not catalog_df.empty:
        df_c = catalog_df.copy()
        major_classes = ["EWSR1/FUS::ETS", "PAX3::FOXO1", "PAX7::FOXO1", "SS18::SSX"]
        def _bucket(val: object) -> str:
            s = str(val or "")
            if s in major_classes:
                return s
            if s == "No Canonical Fusion":
                return "No Canonical Fusion"
            if s == "RNA-seq Unmeasured":
                return "RNA-seq Unmeasured"
            return "Other Canonical"

        df_c["_cls"] = df_c["primary_fusion_class"].map(_bucket)
        # Shorten long disease names cleanly for axis readability
        def _short_dis(val: object) -> str:
            s = str(val or "")
            if "Undifferentiated Pleomorphic" in s:
                return "UPS / MFH"
            if "Gastrointestinal Stromal" in s:
                return "GIST"
            if "Alveolar Soft Part" in s:
                return "ASPS"
            return s

        df_c["_dis"] = df_c["OncotreePrimaryDisease"].map(_short_dis)
        ct = pd.crosstab(df_c["_dis"], df_c["_cls"])
        ct = ct.loc[ct.sum(axis=1).sort_values(ascending=True).index]

        cls_order = [
            ("EWSR1/FUS::ETS", "#1f77b4"),
            ("PAX3::FOXO1", "#d62728"),
            ("PAX7::FOXO1", "#ff7f0e"),
            ("SS18::SSX", "#9467bd"),
            ("Other Canonical", "#2ca02c"),
            ("No Canonical Fusion", "#b0b8c1"),
            ("RNA-seq Unmeasured", "#e0e0e0"),
        ]
        left_pos = np.zeros(len(ct))
        y_pos = np.arange(len(ct))
        for cname, color in cls_order:
            if cname not in ct.columns:
                continue
            vals = ct[cname].to_numpy(dtype=float)
            ax_l.barh(y_pos, vals, left=left_pos, color=color, edgecolor="white", linewidth=0.5, label=cname)
            left_pos += vals
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels(ct.index.tolist(), fontsize=8.5)
        ax_l.set_xlabel("Number of Sarcoma Models (Model.csv)")
        ax_l.set_title("Sarcoma Fusion Landscape & RNA-seq Coverage", fontsize=10.5)
        ax_l.legend(loc="lower right", fontsize=7.5, frameon=True)
        ax_l.grid(axis="x", ls=":", alpha=0.4)
    else:
        ax_l.text(0.5, 0.5, "No fusion catalog data.", ha="center", va="center", color="#666666")
        ax_l.set_xticks([])
        ax_l.set_yticks([])

    # Right panel: spotlight CRISPR genes FP-RMS vs FN-RMS vs Control dot plot
    ax_r = axes[1]
    if rms_crispr_df is not None and not rms_crispr_df.empty:
        if spotlight_genes:
            spot_set = {g.upper() for g in spotlight_genes}
            sub_r = rms_crispr_df[rms_crispr_df["gene_symbol"].isin(spot_set)].copy()
        else:
            sub_r = rms_crispr_df[rms_crispr_df["is_spotlight"].fillna(False).astype(bool)].copy()
        if sub_r.empty:
            sub_r = rms_crispr_df.head(12).copy()
        sub_r = sub_r.sort_values("fp_vs_fn_diff", ascending=True)
        y_r = np.arange(len(sub_r))
        labels_r = [
            f"{r['gene_symbol']}*" if bool(r.get("is_common_essential", False)) else str(r["gene_symbol"])
            for _, r in sub_r.iterrows()
        ]
        fp_vals = pd.to_numeric(sub_r["fp_mean"], errors="coerce").to_numpy()
        fn_vals = pd.to_numeric(sub_r["fn_mean"], errors="coerce").to_numpy()
        ct_vals = pd.to_numeric(sub_r["ctrl_mean"], errors="coerce").to_numpy()

        for i in range(len(sub_r)):
            if np.isfinite(fp_vals[i]) and np.isfinite(fn_vals[i]):
                ax_r.plot([fp_vals[i], fn_vals[i]], [y_r[i], y_r[i]], color="#cccccc", lw=1.5, zorder=1)
        ax_r.scatter(ct_vals, y_r, color="#8c8c8c", s=45, marker="s", zorder=3, label="Control")
        ax_r.scatter(fn_vals, y_r, color="#1f77b4", s=60, zorder=4, label="FN-RMS")
        ax_r.scatter(fp_vals, y_r, color="#d62728", s=65, zorder=5, label="FP-RMS")
        ax_r.axvline(-0.5, color="#555555", ls="--", lw=0.9, label="Dep threshold (-0.5)")
        ax_r.set_yticks(y_r)
        ax_r.set_yticklabels(labels_r, fontsize=8.5)
        ax_r.set_xlabel("Mean CRISPR Gene Effect (lower = more dependent)")
        ax_r.set_title("RMS Spotlight Dependencies (FP-RMS vs FN-RMS)", fontsize=10.5)
        ax_r.legend(loc="upper left", fontsize=7.5, frameon=True)
        ax_r.grid(axis="x", ls=":", alpha=0.4)
    else:
        ax_r.text(0.5, 0.5, "Insufficient FP-RMS / FN-RMS samples.", ha="center", va="center", color="#666666")
        ax_r.set_xticks([])
        ax_r.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pathway_selenocysteine(
    enrich_df: pd.DataFrame,
    seleno_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create 2-panel plot: pan_sarcoma pathway enrichment & selenocysteine/Fe-S CRISPR heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Left panel: pan_sarcoma curated pathway score_mean_diff colored by HC3 full_adj_p < 0.05
    ax_l = axes[0]
    pan_pw = enrich_df[enrich_df["subtype"] == "pan_sarcoma"].copy() if (enrich_df is not None and not enrich_df.empty) else pd.DataFrame()
    if not pan_pw.empty:
        pan_pw["_diff"] = pd.to_numeric(pan_pw["score_mean_diff"], errors="coerce")
        pan_pw = pan_pw.dropna(subset=["_diff"]).sort_values("_diff", ascending=False)
        y_l = np.arange(len(pan_pw))
        vals = pan_pw["_diff"].to_numpy()
        fb_arr = pd.to_numeric(pan_pw["full_adj_beta"], errors="coerce").to_numpy()
        fp_arr = pd.to_numeric(pan_pw["full_adj_p"], errors="coerce").to_numpy()
        colors = [
            "#c8ccd0"
            if v >= 0.0
            else (
                "#d62728"
                if (np.isfinite(b) and b < 0.0 and np.isfinite(p) and p < 0.05)
                else "#7f9bb8"
            )
            for v, b, p in zip(vals, fb_arr, fp_arr)
        ]
        ax_l.barh(y_l, vals, color=colors, edgecolor="white", linewidth=0.4, alpha=0.92)
        ax_l.axvline(0.0, color="#444444", lw=0.8)
        ax_l.set_yticks(y_l)
        ax_l.set_yticklabels(pan_pw["pathway"].tolist(), fontsize=8.0)

        # Annotate MWU FDR cleanly beside each bar
        mwu_fdrs = pd.to_numeric(pan_pw["mwu_incl_ce_fdr"], errors="coerce").to_numpy()
        xmin, xmax = float(min(vals.min(), -0.05)), float(max(vals.max(), 0.05))
        span = max(xmax - xmin, 0.1)
        ax_l.set_xlim(xmin - 0.30 * span, xmax + 0.18 * span)
        for i, (v, q) in enumerate(zip(vals, mwu_fdrs)):
            if not np.isfinite(q):
                continue
            q_lbl = f"q={q:.1e}" if q < 0.01 else f"q={q:.2f}"
            if v < 0:
                ax_l.text(v - 0.02 * span, i, q_lbl, va="center", ha="right", fontsize=6.8, color="#222222")
            else:
                ax_l.text(v + 0.02 * span, i, q_lbl, va="center", ha="left", fontsize=6.8, color="#222222")

        from matplotlib.patches import Patch
        ax_l.legend(
            handles=[
                Patch(facecolor="#d62728", label="Sarcoma-vulnerable & HC3 p < 0.05"),
                Patch(facecolor="#7f9bb8", label="Sarcoma-vulnerable (HC3 NS)"),
                Patch(facecolor="#c8ccd0", label="Non-vulnerable (Sarcoma >= Control)"),
            ],
            loc="lower left",
            fontsize=7.2,
            frameon=True,
        )
        ax_l.set_xlabel("Pathway Score Mean Diff (Sarcoma - Control)")
        ax_l.set_title("Pan-Sarcoma Curated Pathway Enrichment (CRISPR)", fontsize=10.5)
        ax_l.grid(axis="x", ls=":", alpha=0.35)
    else:
        ax_l.text(0.5, 0.5, "No pathway enrichment data.", ha="center", va="center", color="#666666")
        ax_l.set_xticks([])
        ax_l.set_yticks([])

    # Right panel: Subtype x Gene heatmap for core Selenocysteine + Fe-S + ZEB2 cluster
    ax_r = axes[1]
    hm_genes = [
        "GPX4", "PSTK", "SEPSECS", "SEPHS2", "EEFSEC", "SECISBP2",
        "TXNRD1", "TXNDC17", "GLRX3", "FXN", "NFS1", "LYRM4", "ZEB2",
    ]
    if seleno_df is not None and not seleno_df.empty:
        sub_g = seleno_df[seleno_df["gene_symbol"].isin(hm_genes)].copy()
        sub_g["_ord"] = sub_g["gene_symbol"].map({g: i for i, g in enumerate(hm_genes)})
        sub_g = sub_g.sort_values("_ord")

        col_candidates: list[tuple[str, str]] = [
            ("control_mean", "Control"),
            ("sarcoma_mean", "Pan-Sarcoma"),
            ("mean_ewing_sarcoma", "Ewing"),
            ("mean_osteosarcoma", "Osteo"),
            ("mean_rhabdomyosarcoma", "RMS"),
            ("mean_fp_rms", "FP-RMS"),
            ("mean_fn_rms", "FN-RMS"),
            ("mean_liposarcoma", "Lipo"),
            ("mean_synovial_sarcoma", "Synovial"),
            ("mean_undifferentiated_pleomorphic_sarcoma_malignant", "UPS"),
        ]
        avail_cols = [(c, lbl) for c, lbl in col_candidates if c in sub_g.columns]
        if not sub_g.empty and avail_cols:
            mat = sub_g[[c for c, _ in avail_cols]].to_numpy(dtype=float)
            row_labels = [
                f"{r['gene_symbol']}*" if bool(r.get("is_common_essential", False)) else str(r["gene_symbol"])
                for _, r in sub_g.iterrows()
            ]
            col_labels = [lbl for _, lbl in avail_cols]
            hm_df = pd.DataFrame(mat, index=row_labels, columns=col_labels)
            sns.heatmap(
                hm_df,
                ax=ax_r,
                cmap="RdBu",
                center=-0.5,
                vmin=-1.6,
                vmax=0.2,
                annot=True,
                fmt=".2f",
                annot_kws={"size": 7.0},
                linewidths=0.4,
                cbar_kws={"label": "Mean CRISPR Gene Effect"},
            )
            ax_r.set_title("Selenocysteine / Fe-S / ZEB2 Dependency (* = CE)", fontsize=10.5)
            ax_r.tick_params(axis="x", labelsize=8.0, rotation=30)
            ax_r.tick_params(axis="y", labelsize=8.5, rotation=0)
        else:
            ax_r.text(0.5, 0.5, "No selenocysteine gene data.", ha="center", va="center", color="#666666")
            ax_r.set_xticks([])
            ax_r.set_yticks([])
    else:
        ax_r.text(0.5, 0.5, "No selenocysteine gene data.", ha="center", va="center", color="#666666")
        ax_r.set_xticks([])
        ax_r.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_fusion_report_section(
    fusion_audit: dict[str, Any],
    catalog_df: pd.DataFrame,
    rms_crispr_df: pd.DataFrame,
    rms_prism_df: pd.DataFrame,
    config: PipelineConfig,
) -> list[str]:
    if not fusion_audit:
        return []

    lines: list[str] = [
        "",
        "### 融合遺伝子カタログ・妥当性検証 & RMS 融合層別化（FP-RMS vs FN-RMS）",
        "",
        (
            f"- 入力ファイル: `{fusion_audit.get('filename', '')}`（対象肉腫モデル `{fusion_audit.get('total_sarcoma_models', 0)}` 株中 "
            f"RNA-seq カバー **`{fusion_audit.get('rnaseq_covered_models', 0)}` 株**、既知肉腫融合検出 **`{fusion_audit.get('canonical_fusion_detected_models', 0)}` 株**）"
        ),
        "",
    ]

    # Table 1: Disease x Fusion class & concordance
    by_dis = fusion_audit.get("fusion_counts_by_disease", {})
    if by_dis:
        t1_rows: list[list[str]] = []
        for dis, fcounts in sorted(by_dis.items(), key=lambda kv: -sum(kv[1].values())):
            total = sum(fcounts.values())
            unm = fcounts.get("RNA-seq Unmeasured", 0)
            no_fus = fcounts.get("No Canonical Fusion", 0)
            canon_parts = [f"{k}: {v}" for k, v in sorted(fcounts.items(), key=lambda x: -x[1]) if k not in {"RNA-seq Unmeasured", "No Canonical Fusion"}]
            canon_str = ", ".join(canon_parts) if canon_parts else "－"
            short_dis = "UPS / MFH" if "Undifferentiated Pleomorphic" in dis else dis
            t1_rows.append([_md_escape(short_dis), str(total), str(total - unm), canon_str, str(no_fus), str(unm)])
        lines.extend(
            [
                "#### 肉腫サブタイプ別の融合遺伝子検出状況（Model.csv 全株）",
                "",
                _markdown_table(["組織型", "総株数", "RNA-seqあり", "検出された代表融合", "代表融合なし", "RNA-seq未測定"], t1_rows),
                "",
            ]
        )

    # QC / Lineage-mismatch alert table
    qc_rows: list[list[str]] = []
    if catalog_df is not None and not catalog_df.empty and "concordance_flag" in catalog_df.columns:
        qc_df = catalog_df[catalog_df["concordance_flag"].astype(str).str.startswith(("Discordant", "FN-ARMS"))]
        for _, qr in qc_df.iterrows():
            c_ok = "○" if bool(qr.get("in_crispr_dedup_cohort", False)) else "－"
            p_ok = "○" if bool(qr.get("in_prism_dedup_cohort", False)) else "－"
            det = str(qr.get("detected_canonical_fusions", "") or "") if pd.notna(qr.get("detected_canonical_fusions")) else ""
            ffpm_v = qr.get("max_canonical_ffpm")
            det_disp = f"{det} ({float(ffpm_v):.2f})" if (det and pd.notna(ffpm_v)) else (det or "未検出")
            qc_rows.append(
                [
                    _md_escape(qr.get("ModelID", "")),
                    _md_escape(qr.get("CellLineName", "")),
                    _md_escape(qr.get("OncotreePrimaryDisease", "")),
                    f"C:{c_ok} / P:{p_ok}",
                    _md_escape(det_disp),
                    _md_escape(qr.get("concordance_flag", "")),
                ]
            )
    if qc_rows:
        lines.extend(
            [
                "#### 細胞株 QC / 組織型不一致アラート",
                "",
                _markdown_table(["ModelID", "細胞株名", "登録組織型", "コホート採用", "検出融合 (FFPM)", "QC判定"], qc_rows),
                "",
            ]
        )

    # Table 2: RMS histology x molecular fusion
    rms_hist = fusion_audit.get("rms_histology_vs_fusion", {})
    rg = fusion_audit.get("rms_groups", {})
    if rms_hist:
        t2_rows: list[list[str]] = []
        for sub, m in sorted(rms_hist.items()):
            t2_rows.append([_md_escape(sub), str(m.get("FP-RMS", 0)), str(m.get("FN-RMS", 0)), str(m.get("Unmeasured", 0))])
        lines.extend(
            [
                "#### 横紋筋肉腫（RMS）病理亜型 × 分子融合マトリクス",
                "",
                _markdown_table(["OncotreeSubtype", "FP-RMS", "FN-RMS", "RNA-seq未測定"], t2_rows),
                "",
                (
                    f"- 重複除去後の層別化サンプル数 — "
                    f"**CRISPR**: FP-RMS `n={rg.get('crispr', {}).get('fp_n', 0)}`, FN-RMS `n={rg.get('crispr', {}).get('fn_n', 0)}`, 未測定 `n={rg.get('crispr', {}).get('unmeasured_n', 0)}` / "
                    f"**PRISM**: FP-RMS `n={rg.get('prism', {}).get('fp_n', 0)}`, FN-RMS `n={rg.get('prism', {}).get('fn_n', 0)}`, 未測定 `n={rg.get('prism', {}).get('unmeasured_n', 0)}`"
                ),
                "",
            ]
        )

    # Table 3: RMS spotlight CRISPR genes
    if rms_crispr_df is not None and not rms_crispr_df.empty:
        spot_order = [g.upper() for g in config.statistics.fusions.rms_spotlight_genes]
        spot_df = rms_crispr_df[rms_crispr_df["gene_symbol"].isin(set(spot_order))].copy()
        spot_df["_ord"] = spot_df["gene_symbol"].map({g: i for i, g in enumerate(spot_order)})
        spot_df = spot_df.sort_values("_ord")
        if not spot_df.empty:
            t3_rows: list[list[str]] = []
            for _, r in spot_df.iterrows():
                g_disp = f"{r['gene_symbol']}*" if bool(r.get("is_common_essential", False)) else str(r["gene_symbol"])
                t3_rows.append(
                    [
                        _md_escape(g_disp),
                        _fmt_float(r.get("fp_mean"), digits=2),
                        _fmt_float(r.get("fn_mean"), digits=2),
                        _fmt_float(r.get("ctrl_mean"), digits=2),
                        _fmt_float(r.get("fp_vs_fn_diff"), digits=2),
                        _fmt_float(r.get("fp_vs_fn_p")),
                        _md_escape(r.get("selective_group", "")),
                    ]
                )
            lines.extend(
                [
                    "#### RMS 注目遺伝子 CRISPR 依存性比較（FP-RMS vs FN-RMS vs 対照群）",
                    "",
                    _markdown_table(
                        ["遺伝子 (*=CE)", "FP-RMS平均", "FN-RMS平均", "対照平均", "FP−FN差", "FP vs FN p", "選択性区分"],
                        t3_rows,
                    ),
                    "",
                ]
            )

    # Table 4: Top differential FP-RMS vs FN-RMS CRISPR genes & PRISM drugs (exploratory)
    if rms_crispr_df is not None and not rms_crispr_df.empty:
        non_ce = rms_crispr_df[~rms_crispr_df["is_common_essential"].fillna(False).astype(bool)]
        top_fp = non_ce[non_ce["fp_vs_fn_diff"] <= -0.2].sort_values("fp_vs_fn_p").head(5)
        top_fn = non_ce[non_ce["fp_vs_fn_diff"] >= 0.2].sort_values("fp_vs_fn_p").head(5)
        diff_rows: list[list[str]] = []
        for lbl, df_part in (("FP-RMS優先", top_fp), ("FN-RMS優先", top_fn)):
            for _, r in df_part.iterrows():
                diff_rows.append(
                    [
                        lbl,
                        _md_escape(r["gene_symbol"]),
                        _fmt_float(r.get("fp_mean"), digits=2),
                        _fmt_float(r.get("fn_mean"), digits=2),
                        _fmt_float(r.get("fp_vs_fn_diff"), digits=2),
                        _fmt_float(r.get("fp_vs_fn_p")),
                        _fmt_float(r.get("fp_vs_fn_fdr")),
                    ]
                )
        if diff_rows:
            lines.extend(
                [
                    "#### RMS 融合差次 CRISPR 標的 Top 5（探索的）",
                    "",
                    _markdown_table(["方向", "遺伝子", "FP-RMS平均", "FN-RMS平均", "FP−FN差", "p", "FDR"], diff_rows),
                    "",
                ]
            )

    if rms_prism_df is not None and not rms_prism_df.empty:
        act_mask = (
            pd.concat(
                [
                    pd.to_numeric(rms_prism_df["fp_mean"], errors="coerce"),
                    pd.to_numeric(rms_prism_df["fn_mean"], errors="coerce"),
                ],
                axis=1,
            ).min(axis=1)
            <= -0.5
        )
        app_sub = rms_prism_df[rms_prism_df["is_approved"].fillna(False).astype(bool)]
        app_act = app_sub[act_mask.reindex(app_sub.index).fillna(False)]
        all_act = rms_prism_df[act_mask]
        gate_note = ""
        if len(app_act) >= 4:
            target_pool = app_act
        elif len(all_act) >= 4:
            target_pool = all_act
            gate_note = "（承認薬で活性ゲート通過 < 4 件のため全臨床相を表示）"
        else:
            target_pool = app_sub if len(app_sub) >= 6 else rms_prism_df
            gate_note = "（活性ゲート通過 < 4 件のため未フィルタ表示）"
        top_dp = target_pool.sort_values("fp_vs_fn_p").head(8)
        dp_rows: list[list[str]] = []
        for _, r in top_dp.iterrows():
            moa_v = r.get("moa", "")
            moa_str = str(moa_v)[:40] if (pd.notna(moa_v) and str(moa_v).strip()) else "－"
            dp_rows.append(
                [
                    _md_escape(r.get("drug_name", "")),
                    _md_escape(r.get("clinical_phase_norm", "")),
                    _fmt_float(r.get("fp_mean"), digits=2),
                    _fmt_float(r.get("fn_mean"), digits=2),
                    _fmt_float(r.get("fp_vs_fn_diff"), digits=2),
                    _fmt_float(r.get("fp_vs_fn_p")),
                    _fmt_float(r.get("fp_vs_fn_fdr")),
                    _md_escape(moa_str),
                ]
            )
        if dp_rows:
            lines.extend(
                [
                    f"#### RMS 融合差次 PRISM 薬剤 Top 8（承認薬・活性ゲート `min <= -0.5`・探索的）{gate_note}",
                    "",
                    _markdown_table(["薬剤名", "臨床相", "FP-RMS平均", "FN-RMS平均", "FP−FN差", "p", "FDR", "MOA"], dp_rows),
                    "",
                ]
            )

    lines.extend(
        [
            (
                "> **注記**: RNA-seq 未測定株（`OmicsFusionFiltered.csv`・`OmicsExpressionProteinCodingGenesTPMLogp1.csv` の双方に非収載）は "
                "`RNA-seq Unmeasured` とし、`FN-RMS` に誤分類していません。また、`FP-RMS`/`FN-RMS` の各群サンプル数は少数であるため、"
                "差次解析結果は探索的仮説生成として解釈し、`PAX3::FOXO1`・`EWSR1::FLI1` 陽性株での機能検証を前提とします。"
                "`*` は DepMap Common Essentials 除外リスト該当遺伝子（非CEのFDR分母には含めない）。"
            ),
            "",
        ]
    )
    return lines


def _build_pathway_report_section(
    pathway_audit: dict[str, Any],
    enrich_df: pd.DataFrame,
    seleno_df: pd.DataFrame,
    redox_drugs_df: pd.DataFrame,
    couplings_df: pd.DataFrame,
    config: PipelineConfig,
) -> list[str]:
    if not pathway_audit:
        return []

    lines: list[str] = [
        "",
        "### 経路エンリッチメント & セレノシステイン / GPX4 / レドックス軸深掘り",
        "",
    ]

    # Table 1: pan_sarcoma curated pathway enrichment
    pan_pw = enrich_df[enrich_df["subtype"] == "pan_sarcoma"].copy() if (enrich_df is not None and not enrich_df.empty) else pd.DataFrame()
    if not pan_pw.empty:
        t1_rows: list[list[str]] = []
        for _, r in pan_pw.iterrows():
            t1_rows.append(
                [
                    _md_escape(r["pathway"]),
                    f"{int(r['n_genes_total'])} ({int(r['n_genes_ce'])})",
                    _fmt_float(r.get("mwu_incl_ce_fdr")),
                    _fmt_float(r.get("mwu_non_ce_fdr")),
                    _fmt_float(r.get("score_mean_diff"), digits=3),
                    _fmt_float(r.get("full_adj_beta"), digits=3),
                    _fmt_float(r.get("full_adj_p")),
                    _md_escape(r.get("leading_edge_genes", "")),
                ]
            )
        lines.extend(
            [
                "#### キュレーション済み肉腫脆弱性経路エンリッチメント（`pan_sarcoma` CRISPR）",
                "",
                _markdown_table(
                    ["経路", "遺伝子数 (CE)", "MWU FDR(全)", "MWU FDR(非CE)", "スコア差", "HC3全補正β", "HC3全補正p", "Leading-edge (*=CE)"],
                    t1_rows,
                ),
                "",
            ]
        )

    # Table 2: Core Selenocysteine / GPX4 / Fe-S / ZEB2 table
    gpx4_info = pathway_audit.get("gpx4_summary", {})
    if seleno_df is not None and not seleno_df.empty:
        focus_genes = [
            "GPX4", "PSTK", "SEPSECS", "TXNRD1", "EEFSEC", "SECISBP2",
            "SEPHS2", "TXNDC17", "GLRX3", "FXN", "NFS1", "LYRM4", "ZEB2",
            "SLC7A11", "AIFM2", "HMGCR",
        ]
        sub_s = seleno_df[seleno_df["gene_symbol"].isin(set(focus_genes))].copy()
        if sub_s.empty:
            sub_s = seleno_df.head(14)
        t2_rows: list[list[str]] = []
        for _, r in sub_s.iterrows():
            g_disp = f"{r['gene_symbol']}*" if bool(r.get("is_common_essential", False)) else str(r["gene_symbol"])
            ew_v = r.get("mean_ewing_sarcoma")
            rms_v = r.get("mean_rhabdomyosarcoma")
            os_v = r.get("mean_osteosarcoma")
            t2_rows.append(
                [
                    _md_escape(g_disp),
                    _md_escape(r.get("module", "")),
                    _fmt_float(r.get("sarcoma_mean"), digits=2),
                    _fmt_float(r.get("control_mean"), digits=2),
                    _fmt_float(r.get("mean_diff"), digits=2),
                    _fmt_float(r.get("p_value")),
                    _fmt_float(r.get("full_adj_p")),
                    _fmt_float(ew_v, digits=2) if pd.notna(ew_v) else "－",
                    _fmt_float(os_v, digits=2) if pd.notna(os_v) else "－",
                    _fmt_float(rms_v, digits=2) if pd.notna(rms_v) else "－",
                    _md_escape(r.get("confounder_status", "")),
                ]
            )
        lines.extend(
            [
                "#### セレノシステイン / GPX4 / Fe-S / EMT 主要遺伝子詳細（`*` = Common Essential）",
                "",
                _markdown_table(
                    ["遺伝子", "モジュール", "肉腫平均", "対照平均", "差", "p", "HC3全補正p", "Ewing", "Osteo", "RMS", "交絡耐性"],
                    t2_rows,
                ),
                "",
            ]
        )
        if gpx4_info and gpx4_info.get("is_common_essential"):
            lines.extend(
                [
                    (
                        f"> **重要所見（`GPX4*` の Common Essential 除外ギャップ）**: `GPX4` は DepMap `CRISPRInferredCommonEssentials` に含まれるため "
                        "Step 3 の標準優先標的からは除外されていましたが、全遺伝子比較では肉腫平均 "
                        f"`{gpx4_info.get('sarcoma_mean', float('nan')):.2f}` vs 対照 `{gpx4_info.get('control_mean', float('nan')):.2f}`"
                        f"（`mean_diff = {gpx4_info.get('mean_diff', float('nan')):.2f}`, `p = {gpx4_info.get('p_value', float('nan')):.2e}`,"
                        f" HC3全補正 `p = {gpx4_info.get('full_adj_p', float('nan')):.2e}`）とセレノシステイン軸で最大の選択的脆弱性を示しています。"
                    ),
                    "",
                ]
            )

    # Table 3: Redox / Ferroptosis / Mevalonate PRISM drug audit
    if redox_drugs_df is not None and not redox_drugs_df.empty:
        t3_rows: list[list[str]] = []
        for _, r in redox_drugs_df.iterrows():
            in_lib = bool(r.get("in_prism_library", False))
            in_str = "○" if in_lib else "✕ (非収載)"
            best_s = f"{r['best_subtype']} ({float(r['best_subtype_mean_diff']):.2f})" if (in_lib and str(r.get("best_subtype", "")) and pd.notna(r.get("best_subtype_mean_diff"))) else "－"
            cs_raw = r.get("confounder_status")
            note_raw = r.get("note")
            cs_str = str(cs_raw).strip() if pd.notna(cs_raw) else ""
            note_str = str(note_raw).strip() if pd.notna(note_raw) else ""
            tail_note = cs_str if cs_str else (note_str if note_str else "－")
            t3_rows.append(
                [
                    _md_escape(r.get("drug_name", "")),
                    _md_escape(r.get("group", "")),
                    in_str,
                    _md_escape(r.get("clinical_phase_norm", "")) or "－",
                    _fmt_float(r.get("pan_mean_diff"), digits=2) if in_lib else "－",
                    _fmt_float(r.get("pan_p_value")) if in_lib else "－",
                    _fmt_ic50(r.get("sec_ic50_uM")) if in_lib else "－",
                    best_s,
                    _md_escape(tail_note),
                ]
            )
        n_in = pathway_audit.get("n_redox_drugs_in_prism", 0)
        n_tot = pathway_audit.get("n_redox_drugs_total", 0)
        n_abs = pathway_audit.get("n_redox_drugs_absent_tool", 0)
        lines.extend(
            [
                f"#### レドックス / フェロトーシス / メバロン酸経路 PRISM 薬剤監査（収載 {n_in}/{n_tot} 剤、非収載ツール {n_abs} 剤）",
                "",
                _markdown_table(
                    ["薬剤名", "経路群", "PRISM収載", "臨床相", "Pan差", "Pan p", "Sec IC50", "最良サブタイプ(差)", "交絡耐性/注記"],
                    t3_rows,
                ),
                "",
                (
                    "> **レドックス薬剤監査・臨床 PK ギャップの注記**: 直接 GPX4 阻害ツール化合物（`RSL3`, `ML210`, `ML162`, `FIN56`）は "
                    "PRISM Repurposing 24Q2 非収載のため、ウェット検証での直接評価が必要です。"
                    "また、脂溶性スタチン系（`PITAVASTATIN` Sec IC50 `1.34 µM`, `FLUVASTATIN` `0.96 µM` 等）は `clinical_pk_cmax.csv` 未照合ですが、"
                    "通常の脂質異常症用量では蛋白結合率（`PPB > 99%`）が高く血中遊離 Cmax が nM オーダーにとどまるため、"
                    "臨床転用には高用量間欠投与や併用療法の PK/毒性評価が前提となります。"
                ),
                "",
            ]
        )

    # Table 4: Selenocysteine/GPX4 core vulnerability coupling
    if couplings_df is not None and not couplings_df.empty:
        fdr_thr = config.statistics.fdr_threshold
        n_fdr_sig = int((pd.to_numeric(couplings_df["fdr"], errors="coerce") < fdr_thr).sum())
        expr_c = couplings_df[couplings_df["coupling_type"] == "expression"].head(8)
        drug_c = couplings_df[couplings_df["coupling_type"] == "prism_drug"].head(10)
        c_rows: list[list[str]] = []
        for _, r in pd.concat([expr_c, drug_c], ignore_index=True).iterrows():
            ctype = "発現" if r["coupling_type"] == "expression" else "PRISM薬剤"
            c_rows.append(
                [
                    ctype,
                    _md_escape(r.get("display_name", "")),
                    _md_escape(r.get("clinical_phase_norm", "")) or "－",
                    str(int(r["n_samples"])) if pd.notna(r.get("n_samples")) else "0",
                    _fmt_float(r.get("spearman_rho"), digits=2),
                    _fmt_float(r.get("p_value")),
                    _fmt_float(r.get("fdr")),
                    _md_escape(r.get("interpretation", "")),
                ]
            )
        if c_rows:
            lines.append("#### セレノシステイン/GPX4 依存性スコアとの発現・臨床薬剤カップリング（Top 相関）")
            lines.append("")
            if n_fdr_sig == 0:
                lines.extend(
                    [
                        f"> ⚠ 多重検定補正（`FDR < {fdr_thr}`）を満たす相関ペアは **0 件** でした（以下は仮説検証・参考用の探索的上位相関であり、統計的確証ではありません）。",
                        "",
                    ]
                )
            lines.extend(
                [
                    _markdown_table(["種別", "マーカー/薬剤", "臨床相", "n", "Spearman ρ", "p", "FDR", "解釈"], c_rows),
                    "",
                    (
                        "> **符号規約**: `seleno_core_score` は `[PSTK, SEPSECS, EEFSEC, SECISBP2, TXNRD1, GPX4]` の平均 CRISPR スコア（負ほど依存が強い）。"
                        "**発現相関**では負の `ρ` が「高発現＝依存性増強」、**薬剤相関**では正の `ρ` が「セレノシステイン依存株ほど薬剤高感受性（共感受性）」を意味します。"
                    ),
                    "",
                ]
            )

    return lines


def _build_dossier_report_section(dossier_audit: dict[str, Any]) -> list[str]:
    entries = dossier_audit.get("dossiers", []) if dossier_audit else []
    if not entries:
        return []
    rows: list[list[str]] = []
    for e in entries:
        md_rel = f"dossiers/{e['md_file']}"
        png_rel = f"dossiers/{e['png_file']}"
        rows.append(
            [
                _md_escape(e.get("drug_name", "")),
                f"`{e.get('focus_subtype', '')}`",
                _md_escape(" / ".join(e.get("selection_reasons", []))),
                f"{e.get('fda_status') or '－'}/{e.get('pmda_status') or '－'}",
                _md_escape(e.get("sec_ic50_label", "")),
                _md_escape(e.get("pk_ratio_label", "")),
                _md_escape(e.get("pk_tier_label", "")),
                _md_escape(e.get("confounder_status", "")),
                f"[MD]({md_rel}) / [PNG]({png_rel})",
            ]
        )
    return [
        "",
        "### 臨床1ページ薬剤ドシエ（上位候補サマリーカード）",
        "",
        f"自動選定された上位候補 **{len(entries)} 剤** の4パネル視覚ドシエ（[一覧](dossiers/index.md)）を生成しています。",
        "",
        _markdown_table(
            ["薬剤名", "主要対象", "選定根拠", "FDA/PMDA", "Sec IC50", "遊離Cmax/IC50", "PK実現性", "交絡耐性", "リンク"],
            rows,
        ),
        "",
    ]


def plot_biomarker_summary(
    expr_corr_df: pd.DataFrame,
    genetic_df: pd.DataFrame,
    out_path: Path,
    *,
    top_n: int = 12,
) -> None:
    """Create a 2-panel summary plot for expression correlations and genetic stratification."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Left panel: continuous expression biomarker correlations (Spearman rho)
    ax_l = axes[0]
    if expr_corr_df is not None and not expr_corr_df.empty:
        sub_l = expr_corr_df[expr_corr_df["is_significant_hit"].fillna(False).astype(bool)]
        l_title = "Expression Biomarker Correlations (FDR Sig Top)"
        if sub_l.empty:
            sub_l = expr_corr_df[expr_corr_df["is_exploratory_hit"].fillna(False).astype(bool)]
            l_title = "Expression Biomarker Correlations (Exploratory p<0.05)"
        if sub_l.empty:
            sub_l = expr_corr_df
            l_title = "Expression Biomarker Correlations (Top by p-value)"
        sub_l = sub_l.head(top_n).copy().iloc[::-1]
        labels_l = [
            f"{str(r['biomarker_gene'])} × {str(r['drug_name'])[:20]}" for _, r in sub_l.iterrows()
        ]
        vals_l = pd.to_numeric(sub_l["spearman_rho"], errors="coerce").fillna(0.0).to_numpy()
        colors_l = ["#1f77b4" if v < 0 else "#d62728" for v in vals_l]
        ax_l.barh(range(len(sub_l)), vals_l, color=colors_l, alpha=0.88)
        ax_l.set_yticks(range(len(sub_l)))
        ax_l.set_yticklabels(labels_l, fontsize=8)
        ax_l.axvline(0.0, color="#444444", lw=0.8)
        ax_l.set_xlabel("Spearman ρ (negative = high expr sensitive)")
        ax_l.set_title(l_title, fontsize=10)
    else:
        ax_l.text(0.5, 0.5, "No expression correlation data.", ha="center", va="center", color="#666666")
        ax_l.set_xticks([])
        ax_l.set_yticks([])
        ax_l.set_title("Expression Biomarker Correlations", fontsize=10)

    # Right panel: binary genetic biomarker stratification (mean_diff)
    ax_r = axes[1]
    if genetic_df is not None and not genetic_df.empty:
        sub_r = genetic_df[genetic_df["is_significant_hit"].fillna(False).astype(bool)]
        r_title = "Genetic Stratification (FDR Sig Top)"
        if sub_r.empty:
            sub_r = genetic_df[genetic_df["is_exploratory_hit"].fillna(False).astype(bool)]
            r_title = "Genetic Stratification (Exploratory p<0.05)"
        if sub_r.empty:
            sub_r = genetic_df
            r_title = "Genetic Stratification (Top by p-value)"
        sub_r = sub_r.head(top_n).copy().iloc[::-1]
        labels_r = [
            f"{str(r['biomarker_name'])} × {str(r['drug_name'])[:18]}" for _, r in sub_r.iterrows()
        ]
        vals_r = pd.to_numeric(sub_r["mean_diff"], errors="coerce").fillna(0.0).to_numpy()
        colors_r = ["#d62728" if v < 0 else "#2ca02c" for v in vals_r]
        ax_r.barh(range(len(sub_r)), vals_r, color=colors_r, alpha=0.88)
        ax_r.set_yticks(range(len(sub_r)))
        ax_r.set_yticklabels(labels_r, fontsize=8)
        ax_r.axvline(0.0, color="#444444", lw=0.8)
        ax_r.set_xlabel("mean_diff (pos - neg; <0 = alt sensitive, >0 = WT sensitive)")
        ax_r.set_title(r_title, fontsize=10)
    else:
        ax_r.text(0.5, 0.5, "No genetic stratification data.", ha="center", va="center", color="#666666")
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        ax_r.set_title("Genetic Biomarker Stratification", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _format_approval_phase(row: pd.Series) -> str:
    if bool(row.get("is_approved", False)):
        st = str(row.get("clinical_repurposing_status", "") or "").strip()
        if st == "jp_approved_offlabel":
            return "承認(国内適応外)"
        if st == "known_sarcoma_standard":
            return "承認(標準薬)"
        return "承認"
    phase = str(row.get("clinical_phase_norm", "") or "").strip()
    return phase or "－"


def _build_biomarker_report_section(
    biomarker_audit: dict[str, Any],
    expr_corr_df: pd.DataFrame,
    genetic_df: pd.DataFrame,
    config: PipelineConfig,
) -> list[str]:
    if not biomarker_audit:
        return []

    lines: list[str] = [
        "",
        "### DepMap 発現検証・バイオマーカー層別化サマリー（Companion Diagnostics）",
        "",
    ]

    # Sub-table 1: CRISPR target expression validation summary per subtype
    tgt_expr = biomarker_audit.get("target_expression_validation", {})
    if tgt_expr:
        t_rows: list[list[str]] = []
        for s_slug in sorted(tgt_expr.keys(), key=lambda x: (0 if x == "pan_sarcoma" else 1, x)):
            info = tgt_expr[s_slug]
            low_genes = info.get("low_or_unexpressed_priority_genes") or []
            low_str = ", ".join(low_genes) if low_genes else "なし"
            t_rows.append(
                [
                    s_slug,
                    str(info.get("n_expr_sarcoma_models", 0)),
                    str(info.get("n_priority_total", 0)),
                    str(info.get("n_priority_expressed", 0)),
                    str(info.get("n_priority_low_or_unexpressed", 0)),
                    _md_escape(low_str),
                ]
            )
        lines.extend(
            [
                f"#### CRISPR 優先標的の mRNA 発現検証（`log2(TPM+1) >= "
                f"{biomarker_audit.get('parameters', {}).get('expressed_tpm_logp1_threshold', 1.0)}` かつ "
                f"`発現株割合 >= {biomarker_audit.get('parameters', {}).get('min_expressed_fraction', 0.5)}`）",
                "",
                _markdown_table(
                    ["サブタイプ", "発現検証 n", "優先標的数", "発現確認済み ✓", "低/非発現 ⚠", "低発現遺伝子"],
                    t_rows,
                ),
                "",
            ]
        )

    # Sub-table 1b: Genetic biomarker coverage & testing denominator summary
    gen_meta = biomarker_audit.get("genetic_biomarkers", {})
    if gen_meta:
        gm_rows: list[list[str]] = []
        for bm_name, info in gen_meta.items():
            gm_rows.append(
                [
                    _md_escape(bm_name),
                    _md_escape(info.get("mode", "")),
                    str(info.get("n_positive", 0)),
                    str(info.get("n_negative", 0)),
                    str(info.get("n_uncalled", 0)),
                    str(info.get("n_drugs_tested", 0)) if info.get("tested") else "スキップ",
                    str(info.get("n_significant_hits", 0)) if info.get("tested") else "－",
                ]
            )
        lines.extend(
            [
                "#### 遺伝子バイオマーカーのカバレッジ・検定薬剤数サマリー",
                "",
                _markdown_table(
                    ["バイオマーカー", "判定方式", "陽性 n", "陰性 n", "判定不能(欠損) n", "検定薬剤数", "FDR有意数"],
                    gm_rows,
                ),
                "",
            ]
        )

    # Sub-table 2: Continuous expression biomarker correlations Top 15
    if not expr_corr_df.empty:
        sig_e = expr_corr_df[expr_corr_df["is_significant_hit"].fillna(False).astype(bool)]
        if not sig_e.empty:
            show_e = sig_e.head(15)
            e_heading = "#### 発現バイオマーカー × 臨床薬感受性相関 Top 15（バイオマーカー内 FDR 有意・奏効群活性確認済み）"
            e_note = ""
        else:
            expl_e = expr_corr_df[expr_corr_df["is_exploratory_hit"].fillna(False).astype(bool)]
            if not expl_e.empty:
                show_e = expl_e.head(15)
                e_heading = f"#### 発現バイオマーカー × 臨床薬感受性相関 Top 15（参考：探索的 p < {config.statistics.exploratory_p_threshold}）"
                e_note = "> ⚠ バイオマーカー内 FDR と活性基準を満たす有意相関は 0 件でした。以下は探索的（名目 p < 0.05）参考情報です。"
            else:
                show_e = expr_corr_df.head(15)
                e_heading = "#### 発現バイオマーカー × 臨床薬感受性相関 Top 15（参考：p 値上位）"
                e_note = "> ⚠ FDR 有意・探索的基準を満たす相関は 0 件でした。"

        e_rows: list[list[str]] = []
        for _, r in show_e.iterrows():
            direction = "高発現で高感受性" if str(r.get("sensitivity_direction", "")) == "high_expr_sensitive" else "低発現で高感受性"
            pan_tox = "⚠" if bool(r.get("is_pan_toxic", False)) else "－"
            n_val = str(int(r["n_samples"])) if pd.notna(r.get("n_samples")) else "－"
            e_rows.append(
                [
                    _md_escape(r.get("biomarker_gene", "")),
                    _md_escape(r.get("drug_name", "")),
                    _format_approval_phase(r),
                    n_val,
                    direction,
                    _fmt_float(r.get("responder_mean"), digits=2),
                    _fmt_float(r.get("high_minus_low_diff"), digits=2),
                    _fmt_float(r.get("spearman_rho"), digits=2),
                    _fmt_float(r.get("spearman_fdr")),
                    _fmt_float(r.get("spearman_fdr_global")),
                    _fmt_float(r.get("subtype_adj_p")),
                    pan_tox,
                    _fmt_ic50(r.get("sec_ic50_sarcoma_median_uM")),
                ]
            )
        lines.append(e_heading)
        lines.append("")
        if e_note:
            lines.extend([e_note, ""])
        lines.append(
            _markdown_table(
                ["バイオマーカー", "薬剤名", "承認/Phase", "n", "方向性", "奏効群平均", "高-低差", "Spearman ρ", "内FDR", "全体FDR", "サブタイプ補正 p", "汎毒性", "Sec IC50(全体)"],
                e_rows,
            )
        )
        lines.append("")

    # Sub-table 3: Genetic mutation / CN biomarker stratification Top 15
    if not genetic_df.empty:
        sig_g = genetic_df[genetic_df["is_significant_hit"].fillna(False).astype(bool)]
        if not sig_g.empty:
            show_g = sig_g.head(15)
            g_heading = "#### 遺伝子変異／コピー数バイオマーカー層別化 Top 15（バイオマーカー内 FDR 有意・MWU整合・奏効群活性確認済み）"
            g_note = ""
        else:
            expl_g = genetic_df[genetic_df["is_exploratory_hit"].fillna(False).astype(bool)]
            if not expl_g.empty:
                show_g = expl_g.head(15)
                g_heading = f"#### 遺伝子変異／コピー数バイオマーカー層別化 Top 15（参考：探索的 p < {config.statistics.exploratory_p_threshold}）"
                g_note = "> ⚠ バイオマーカー内 FDR・MWU 整合・活性基準を満たす有意差は 0 件でした。以下は探索的（名目 p < 0.05）参考情報です。"
            else:
                show_g = genetic_df.head(15)
                g_heading = "#### 遺伝子変異／コピー数バイオマーカー層別化 Top 15（参考：p 値上位）"
                g_note = "> ⚠ FDR 有意・探索的基準を満たす層別化ヒットは 0 件でした。"

        g_rows: list[list[str]] = []
        for _, r in show_g.iterrows():
            pan_tox = "⚠" if bool(r.get("is_pan_toxic", False)) else "－"
            n_pair = f"{int(r['n_positive'])}/{int(r['n_negative'])}" if pd.notna(r.get("n_positive")) and pd.notna(r.get("n_negative")) else "－"
            g_rows.append(
                [
                    _md_escape(r.get("biomarker_name", "")),
                    _md_escape(r.get("responder_arm", "")),
                    n_pair,
                    _md_escape(r.get("drug_name", "")),
                    _format_approval_phase(r),
                    _fmt_float(r.get("responder_mean"), digits=2),
                    _fmt_float(r.get("mean_diff")),
                    _fmt_float(r.get("fdr")),
                    _fmt_float(r.get("fdr_global")),
                    _fmt_float(r.get("mwu_p")),
                    _fmt_float(r.get("subtype_adj_p")),
                    pan_tox,
                    _fmt_ic50(r.get("sec_ic50_sarcoma_median_uM")),
                ]
            )
        lines.append(g_heading)
        lines.append("")
        if g_note:
            lines.extend([g_note, ""])
        lines.append(
            _markdown_table(
                ["バイオマーカー", "奏効群", "n (陽性/陰性)", "薬剤名", "承認/Phase", "奏効群平均", "mean_diff", "内FDR", "全体FDR", "MWU p", "サブタイプ補正 p", "汎毒性", "Sec IC50(全体)"],
                g_rows,
            )
        )
        lines.append("")

    params = biomarker_audit.get("parameters", {})
    lines.extend(
        [
            (
                "> **バイオマーカー判定・活性ゲート・交絡補正の注記**: `mut_or_del` は `OmicsSomaticMutationsMatrixDamaging`（LoF）・"
                "`OmicsSomaticMutationsMatrixHotspot`（ホットスポット）・`OmicsAbsoluteCNGene`（ホモ欠失 `CN <= "
                f"{params.get('cn_del_threshold', 0.5)}`）の複合判定、増幅（`cn_amp`）は `CN >= {params.get('cn_amp_threshold', 6.0)}` "
                "で定義し、欠損株は陰性に誤分類せず除外（`NaN`）しています。不活性ノイズ薬を除外するため、有意判定には"
                f"**奏効群平均 PRISM <= `{params.get('responder_mean_max', -0.5)}`**（連続相関はさらに `|高-低差| >= "
                f"{params.get('corr_high_low_diff_abs_min', 0.5)}`、遺伝子層別化は小標本歪み対策として `MWU p < "
                f"{config.statistics.exploratory_p_threshold}`）を課しています。"
                "`内FDR` は各バイオマーカー単体内の BH-FDR、`全体FDR` は全バイオマーカー横断の BH-FDR です。"
                "`Sec IC50(全体)` は未層別の `pan_sarcoma` 全体中央値であり、バイオマーカー奏効群別の IC50 ではありません。"
                "`サブタイプ補正 p` は `OncotreePrimaryDisease` を固定効果とした Frisch-Waugh-Lovell OLS によりサブタイプ交絡を調整した p 値です。"
                "なお、`ATRX` 等の構造異常・欠失主体遺伝子は点変異マトリクス単独では陽性株が過小評価される可能性があります。"
            ),
            "",
        ]
    )
    return lines


def _package_versions() -> dict[str, str]:
    pkgs = [
        "sarcoma-drug-discovery",
        "pandas",
        "numpy",
        "scipy",
        "statsmodels",
        "matplotlib",
        "seaborn",
        "requests",
        "pydantic",
        "PyYAML",
    ]
    versions: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in pkgs:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _build_positive_control_section(
    config: PipelineConfig,
    drug_dfs: dict[str, pd.DataFrame],
    target_dfs: dict[str, pd.DataFrame],
    common_essentials: set[str] | None = None,
) -> str:
    essentials_upper = {g.strip().upper() for g in (common_essentials or set())}
    lines: list[str] = []
    primary_drug_df = drug_dfs.get("pan_sarcoma")
    if primary_drug_df is None and drug_dfs:
        primary_drug_df = next(iter(drug_dfs.values()))

    lines.append("### 2.1 既知の肉腫標準薬（2D培養評価対象）")
    if primary_drug_df is not None and not primary_drug_df.empty:
        drug_rows: list[list[str]] = []
        norm_col = primary_drug_df["drug_name"].map(normalize_drug_name)
        for drug in config.positive_controls.known_sarcoma_drugs:
            d_norm = normalize_drug_name(drug)
            match = primary_drug_df[norm_col == d_norm]
            if match.empty:
                drug_rows.append([_md_escape(drug), "未検出", "－", "－", "－", "－"])
            else:
                r = match.iloc[0]
                rank_idx = int(match.index[0]) + 1
                drug_rows.append(
                    [
                        _md_escape(drug),
                        f"{rank_idx} / {len(primary_drug_df)}",
                        _md_escape(r.get("tier", "")),
                        _fmt_float(r.get("mean_diff")),
                        _fmt_float(r.get("fdr")),
                        "⚠汎毒性" if bool(r.get("is_pan_toxic", False)) else "通常",
                    ]
                )
        lines.append(_markdown_table(["標準薬", "順位", "Tier", "mean_diff", "FDR", "注記"], drug_rows))
    else:
        lines.append("PRISM 結果が存在しないため確認できません。")

    lines.append("")
    lines.append(
        "> 注: イホスファミド・シクロホスファミド・ダカルバジン等の肝 CYP 代謝プロドラッグは 2D 培養では偽陰性となるため、本表の解釈には注意が必要です。"
    )
    lines.append("")
    lines.append("### 2.2 既知のサブタイプ特異的ドライバー／依存遺伝子")
    driver_rows: list[list[str]] = []
    for sub_key, genes in config.positive_controls.known_drivers_by_subtype.items():
        # Look up exact slug or substring match in available subtype target tables.
        t_df = target_dfs.get(sub_key)
        used_slug = sub_key
        if t_df is None:
            for slug, cand in target_dfs.items():
                if sub_key in slug:
                    t_df = cand
                    used_slug = slug
                    break
        if t_df is None or t_df.empty:
            for g in genes:
                note = "共通必須として除外 (Common Essential)" if g.upper() in essentials_upper else "対象外/不足"
                driver_rows.append([sub_key, g, note, "－", "－", "－"])
            continue
        for g in genes:
            m = t_df[t_df["gene_symbol"].astype(str).str.upper() == g.upper()]
            if m.empty:
                note = "共通必須として除外 (Common Essential)" if g.upper() in essentials_upper else "未検出/除外"
                driver_rows.append([used_slug, g, note, "－", "－", "－"])
            else:
                r = m.iloc[0]
                driver_rows.append(
                    [
                        used_slug,
                        g,
                        f"{int(m.index[0]) + 1} / {len(t_df)}",
                        _fmt_float(r.get("mean_diff")),
                        _fmt_float(r.get("fdr")),
                        "○" if bool(r.get("is_priority_target", False)) else "－",
                    ]
                )
    if driver_rows:
        lines.append(_markdown_table(["サブタイプ", "遺伝子", "順位", "mean_diff", "FDR", "優先標的"], driver_rows))
    else:
        lines.append("登録されたドライバー遺伝子はありません。")
    return "\n".join(lines)


def _build_sensitivity_report_section(
    overlap_df: pd.DataFrame,
    slfn_df: pd.DataFrame,
    gpx4_df: pd.DataFrame,
    osteo_df: pd.DataFrame,
) -> list[str]:
    """Render reproducible sensitivity analysis tables in results/report.md."""
    if overlap_df.empty and slfn_df.empty and gpx4_df.empty and osteo_df.empty:
        return []

    lines: list[str] = [
        "",
        "### 感度分析・再現性検証サマリー（Sensitivity Analyses）",
        "",
    ]

    if not overlap_df.empty:
        ov_rows: list[list[str]] = []
        for _, r in overlap_df.iterrows():
            rate = r.get("overlap_rate_of_secondary")
            rate_str = f"{float(rate) * 100:.0f}%" if pd.notna(rate) and np.isfinite(float(rate)) else "－"
            val_str = "✓" if (pd.notna(r.get("sec_validated")) and bool(r.get("sec_validated"))) else "－"
            fdr_val_str = "✓" if (pd.notna(r.get("sec_fdr_validated")) and bool(r.get("sec_fdr_validated"))) else "－"
            ov_rows.append(
                [
                    str(r.get("cohort", "")),
                    _md_escape(r.get("drug_name", "")),
                    str(int(r["n_primary"])) if pd.notna(r.get("n_primary")) else "－",
                    str(int(r["n_secondary"])) if pd.notna(r.get("n_secondary")) else "－",
                    f"{int(r['n_overlap'])}/{int(r['n_secondary'])} ({rate_str})"
                    if pd.notna(r.get("n_overlap")) and pd.notna(r.get("n_secondary")) and int(r["n_secondary"]) > 0
                    else "0/0",
                    _fmt_float(r.get("sec_auc_p_value")),
                    _fmt_float(r.get("sec_auc_fdr")),
                    _fmt_float(r.get("sec_auc_mwu_p")),
                    val_str,
                    fdr_val_str,
                ]
            )
        lines.extend(
            [
                "#### Primary vs Secondary 細胞株重複（`sensitivity_primary_secondary_overlap.csv`）",
                "",
                _markdown_table(
                    ["コホート", "薬剤名", "Pri n", "Sec n", "重複率", "Welch p", "BH-FDR(Welch由来)", "MWU p", "名目検証", "FDR検証"],
                    ov_rows,
                ),
                "",
            ]
        )

    if not slfn_df.empty:
        sl_rows: list[list[str]] = []
        for _, r in slfn_df.iterrows():
            sl_rows.append(
                [
                    _md_escape(r.get("drug_name", "")),
                    str(int(r["n_all"])) if pd.notna(r.get("n_all")) else "－",
                    _fmt_float(r.get("spearman_rho_all"), digits=3),
                    _fmt_float(r.get("spearman_p_all")),
                    f"{int(r['n_ewing'])} / {_fmt_float(r.get('spearman_rho_ewing'), digits=3)} / {_fmt_float(r.get('spearman_p_ewing'))}"
                    if pd.notna(r.get("n_ewing"))
                    else "－",
                    f"{int(r['n_non_ewing'])} / {_fmt_float(r.get('spearman_rho_non_ewing'), digits=3)} / {_fmt_float(r.get('spearman_p_non_ewing'))}"
                    if pd.notna(r.get("n_non_ewing"))
                    else "－",
                    _fmt_float(r.get("subtype_adj_beta"), digits=3),
                    _fmt_float(r.get("subtype_adj_p")),
                    "○" if bool(r.get("in_biomarker_csv", False)) else "×",
                ]
            )
        scope_note = str(slfn_df["fdr_scope"].iloc[0]) if "fdr_scope" in slfn_df.columns else ""
        lines.extend(
            [
                "#### `SLFN11` サブタイプ層別化・調整後相関（`sensitivity_slfn11_stratified.csv`）",
                "",
                _markdown_table(
                    ["薬剤名", "全体n", "全体ρ", "全体p", "Ewing (n/ρ/p)", "非Ewing (n/ρ/p)", "サブタイプ補正β", "補正p", "BM CSV"],
                    sl_rows,
                ),
                "",
                f"> FDR スコープ: `{scope_note}`（トランスクリプトーム全体ではなく検証パネル内 BH-FDR）。",
                "",
            ]
        )

    if not gpx4_df.empty:
        g_rows: list[list[str]] = []
        for _, r in gpx4_df.iterrows():
            ci_str = (
                f"[{_fmt_float(r.get('no_ewing_ci95_low'), digits=3)}, {_fmt_float(r.get('no_ewing_ci95_high'), digits=3)}]"
                if pd.notna(r.get("no_ewing_ci95_low")) and pd.notna(r.get("no_ewing_ci95_high"))
                else "－"
            )
            g_rows.append(
                [
                    _md_escape(r.get("gene_symbol", "")),
                    _fmt_float(r.get("no_ewing_mean_diff"), digits=3),
                    ci_str,
                    _fmt_float(r.get("no_ewing_welch_p")),
                    _fmt_float(r.get("no_ewing_panel_bh_fdr_welch")),
                    _fmt_float(r.get("no_ewing_full_adj_beta"), digits=3),
                    _fmt_float(r.get("no_ewing_full_adj_p")),
                    _fmt_float(r.get("no_ewing_panel_bh_fdr_hc3_full")),
                ]
            )
        scope_note = str(gpx4_df["fdr_scope"].iloc[0]) if "fdr_scope" in gpx4_df.columns else ""
        lines.extend(
            [
                "#### `GPX4` / セレノシステイン軸 Ewing 除外感度分析（`sensitivity_gpx4_ewing_excluded.csv`）",
                "",
                _markdown_table(
                    ["遺伝子", "Ewing除外diff", "95% CI (Welch)", "Welch p", "パネルFDR(Welch)", "HC3全補正β", "HC3全補正p", "パネルFDR(HC3)"],
                    g_rows,
                ),
                "",
                f"> FDR スコープ: `{scope_note}`（ゲノムワイドではなく対象パネル内 BH-FDR）。",
                "",
            ]
        )

    if not osteo_df.empty:
        o_rows: list[list[str]] = []
        for _, r in osteo_df.iterrows():
            ci_str = (
                f"[{_fmt_float(r.get('ci95_low_excl'), digits=3)}, {_fmt_float(r.get('ci95_high_excl'), digits=3)}]"
                if pd.notna(r.get("ci95_low_excl")) and pd.notna(r.get("ci95_high_excl"))
                else "－"
            )
            o_rows.append(
                [
                    _md_escape(r.get("gene_symbol", "")),
                    _fmt_float(r.get("mean_all"), digits=3),
                    _fmt_float(r.get("mean_excl"), digits=3),
                    _fmt_float(r.get("delta_mean"), digits=3),
                    ci_str,
                    _fmt_float(r.get("welch_p_excl")),
                    _fmt_float(r.get("panel_bh_fdr_excl")),
                ]
            )
        excl_ids = str(osteo_df["excluded_model_ids"].iloc[0]) if "excluded_model_ids" in osteo_df.columns else "none"
        scope_note = str(osteo_df["fdr_scope"].iloc[0]) if "fdr_scope" in osteo_df.columns else ""
        lines.extend(
            [
                f"#### 骨肉腫 QC 不一致株（`{excl_ids}`）除外感度分析（`sensitivity_osteosarcoma_qc_excluded.csv`）",
                "",
                _markdown_table(
                    ["遺伝子", "全OS平均", "除外後平均", "Δ平均", "95% CI (差)", "Welch p (除外後)", "パネルFDR"],
                    o_rows,
                ),
                "",
                f"> FDR スコープ: `{scope_note}`。",
                "",
            ]
        )

    return lines


def _build_external_validation_report_section(
    external_audit: dict[str, Any],
    ctrp_df: pd.DataFrame,
    gdsc_df: pd.DataFrame,
    overlap_df: pd.DataFrame,
) -> list[str]:
    """Render Phase 3A external validation summary tables in results/report.md."""
    if not external_audit or (ctrp_df.empty and gdsc_df.empty):
        return []

    lines: list[str] = [
        "",
        "### 独立外部検証サマリー（Phase 3A: CTRP v2 & GDSC1/GDSC2）",
        "",
        "- 感度指標の統一符号規約: **AUC が低いほど肉腫が高感受性**（CTRP v2 ORCESTRA 版は `AUC = 1.0 - aac_recomputed`、GDSC1/2 は元の `AUC` を使用）。",
        (
            f"- PRISM 独立性判定範囲: `{external_audit.get('prism_reference_scope', 'unspecified')}`"
            "（患者重複除去前の PRISM 測定済み `ModelID` と、同一 `PatientID` の兄弟株を重複側に分類）"
        ),
        "- 外部図表: `external_validation_summary.png`",
        "",
    ]

    if not ctrp_df.empty:
        ev = ctrp_df[
            (ctrp_df["status"] == "evaluated")
            & (
                ctrp_df["cohort"].isin(
                    [
                        "pan_sarcoma",
                        "ewing_excluded",
                        "pan_sarcoma_prism_overlap",
                        "pan_sarcoma_non_prism_independent",
                    ]
                )
            )
        ]
        if not ev.empty:
            rows: list[list[str]] = []
            for _, r in ev.iterrows():
                ci_str = (
                    f"[{_fmt_float(r.get('ci95_low'), digits=3)}, {_fmt_float(r.get('ci95_high'), digits=3)}]"
                    if pd.notna(r.get("ci95_low")) and pd.notna(r.get("ci95_high"))
                    else "－"
                )
                rows.append(
                    [
                        str(r.get("cohort", "")),
                        _md_escape(r.get("drug_name", "")),
                        str(int(r["n_sarcoma"])) if pd.notna(r.get("n_sarcoma")) else "－",
                        _fmt_float(r.get("mean_diff_auc"), digits=3),
                        ci_str,
                        _fmt_float(r.get("welch_p")),
                        _fmt_float(r.get("panel_bh_fdr_welch")),
                        _fmt_float(r.get("mwu_p")),
                        _fmt_float(r.get("full_adj_p")),
                        _fmt_float(r.get("crispr_gpx4_rho"), digits=2),
                    ]
                )
            lines.extend(
                [
                    "#### CTRP v2 直接 `GPX4` 阻害剤・重複薬検証（`external_ctrp_gpx4_validation.csv`）",
                    "",
                    _markdown_table(
                        ["コホート", "薬剤名", "肉腫n", "AUC差", "95% CI", "Welch p", "パネルFDR", "MWU p", "HC3全補正p", "GPX4 CRISPR ρ"],
                        rows,
                    ),
                    "",
                ]
            )

    if not gdsc_df.empty:
        ev = gdsc_df[
            (gdsc_df["status"] == "evaluated")
            & (
                gdsc_df["cohort"].isin(
                    [
                        "ewing_sarcoma",
                        "ewing_sarcoma_prism_overlap",
                        "ewing_sarcoma_non_prism_independent",
                        "pan_sarcoma",
                    ]
                )
            )
        ]
        if not ev.empty:
            rows = []
            for _, r in ev.iterrows():
                ci_str = (
                    f"[{_fmt_float(r.get('ci95_low'), digits=3)}, {_fmt_float(r.get('ci95_high'), digits=3)}]"
                    if pd.notna(r.get("ci95_low")) and pd.notna(r.get("ci95_high"))
                    else "－"
                )
                rows.append(
                    [
                        str(r.get("dataset", "")),
                        str(r.get("cohort", "")),
                        _md_escape(r.get("drug_name", "")),
                        str(int(r["n_sarcoma"])) if pd.notna(r.get("n_sarcoma")) else "－",
                        _fmt_float(r.get("mean_diff_auc"), digits=3),
                        ci_str,
                        _fmt_float(r.get("welch_p")),
                        _fmt_float(r.get("panel_bh_fdr_welch")),
                        _fmt_float(r.get("full_adj_p")),
                        _fmt_ic50(r.get("sarcoma_median_ic50_uM")),
                    ]
                )
            lines.extend(
                [
                    "#### GDSC2 / GDSC1 独立薬剤検証（`external_gdsc_drug_validation.csv`）",
                    "",
                    _markdown_table(
                        ["データ", "コホート", "薬剤名", "肉腫n", "AUC差", "95% CI", "Welch p", "パネルFDR", "HC3全補正p", "IC50中央値"],
                        rows,
                    ),
                    "",
                ]
            )

    if not overlap_df.empty:
        ov_show = overlap_df[
            (overlap_df["status"].isin(["evaluated", "evaluated_prism_meta_missing"]))
            & (overlap_df["cohort"].isin(["pan_sarcoma", "ewing_sarcoma"]))
        ]
        if not ov_show.empty:
            def _fmt_opt_int(val: Any) -> str:
                return str(int(val)) if pd.notna(val) else "－"

            ov_rows = [
                [
                    str(r.get("dataset", "")),
                    str(r.get("cohort", "")),
                    _md_escape(r.get("drug_name", "")),
                    _fmt_opt_int(r.get("n_external_sarcoma")),
                    _fmt_opt_int(r.get("n_prism_overlap_any")),
                    _fmt_opt_int(r.get("n_independent_non_prism_any")),
                ]
                for _, r in ov_show.iterrows()
            ]
            lines.extend(
                [
                    "#### 外部データセット × PRISM 細胞株重複・独立株数（`external_cell_line_overlap.csv`）",
                    "",
                    _markdown_table(
                        ["データ", "コホート", "薬剤名", "外部肉腫n", "PRISM重複n", "PRISM非重複独立n"],
                        ov_rows,
                    ),
                    "",
                ]
            )

    return lines


def _build_patient_cohort_report_section(
    patient_audit: dict[str, Any],
    pathway_df: pd.DataFrame,
    survival_df: pd.DataFrame,
    tme_corr_df: pd.DataFrame,
) -> list[str]:
    """Render Phase 3B TCGA-SARC patient cohort summary in results/report.md."""
    if not patient_audit or not patient_audit.get("source_present"):
        return []

    lm = patient_audit.get("load_meta", {})
    sub_counts = lm.get("subtype_counts", {})
    sub_str = ", ".join(f"{k}={v}" for k, v in sub_counts.items())
    lines: list[str] = [
        "",
        "### 実患者コホート照合サマリー（Phase 3B: TCGA-SARC PanCancer Atlas）",
        "",
        f"- 解析患者数: **`{lm.get('n_patients_analyzed', 0)}`**（重複除去 `{lm.get('n_duplicate_samples_removed', 0)}`、正常検体除外 `{lm.get('n_normal_samples_excluded', 0)}`、非肉腫組織除外 `{lm.get('n_excluded_non_sarcoma_histology', 0)}`）",
        f"- サブタイプ内訳: {sub_str}",
        f"- 発現変換: `{lm.get('expression_transform', 'unknown')}` / 外部図表: `patient_tcga_sarc_summary.png`",
        f"- **カバレッジ上の注意**: {patient_audit.get('pediatric_coverage_note', '')}",
        f"- **バルク純度の限界**: {patient_audit.get('bulk_purity_limitation_note', '')}",
        "",
    ]

    if not pathway_df.empty:
        kw_rows = pathway_df[
            (pathway_df["subtype"] == "all_tcga_sarc")
            & (pathway_df["signature_group"] == "primary_pathway")
        ]
        if not kw_rows.empty:
            p_rows = [
                [
                    _md_escape(r.get("signature", "")),
                    f"{int(r.get('n_genes_present', 0))}/{int(r.get('n_genes_total', 0))}",
                    _fmt_float(r.get("mean_log2_expr"), digits=2),
                    _fmt_float(r.get("kw_stat_across_subtypes"), digits=2),
                    _fmt_float(r.get("kw_p_across_subtypes")),
                    _fmt_float(r.get("kw_panel_bh_fdr")),
                ]
                for _, r in kw_rows.iterrows()
            ]
            lines.extend(
                [
                    "#### サブタイプ横断発現差（Kruskal-Wallis、`patient_tcga_sarc_pathway_scores.csv`）",
                    "",
                    _markdown_table(
                        ["シグネチャ", "遺伝子数", "平均log2発現", "KW統計量", "KW p", "パネルFDR"],
                        p_rows,
                    ),
                    "",
                ]
            )

    if not survival_df.empty:
        sv_ev = survival_df[
            (survival_df["status"] == "evaluated")
            & (survival_df["signature_group"] == "primary_pathway")
        ]
        if not sv_ev.empty:
            s_rows = []
            for _, r in sv_ev.iterrows():
                ci_str = (
                    f"[{_fmt_float(r.get('adj_ci95_low'), digits=2)}, {_fmt_float(r.get('adj_ci95_high'), digits=2)}]"
                    if pd.notna(r.get("adj_ci95_low")) and pd.notna(r.get("adj_ci95_high"))
                    else "－"
                )
                ph_ok = r.get("ph_assumption_ok")
                ph_str = "OK" if ph_ok is True else ("要注意" if ph_ok is False else "－")
                s_rows.append(
                    [
                        str(r.get("endpoint", "")),
                        _md_escape(r.get("signature", "")),
                        f"{int(r.get('n_events', 0))}/{int(r.get('n_patients', 0))}",
                        _fmt_float(r.get("logrank_p")),
                        _fmt_float(r.get("uni_hr"), digits=2),
                        _fmt_float(r.get("adj_hr"), digits=2),
                        ci_str,
                        _fmt_float(r.get("adj_p")),
                        _fmt_float(r.get("panel_bh_fdr_adj")),
                        _fmt_float(r.get("tme_adj_hr"), digits=2),
                        _fmt_float(r.get("tme_adj_p")),
                        ph_str,
                    ]
                )
            lines.extend(
                [
                    "#### 生存解析（OS / PFS、1 SD あたり、`patient_tcga_sarc_survival.csv`）",
                    "",
                    _markdown_table(
                        ["Endpoint", "シグネチャ", "イベント/n", "Log-rank p", "単変量HR", "調整HR", "95% CI", "調整p", "調整FDR", "TME調整HR", "TME調整p", "PH仮定"],
                        s_rows,
                    ),
                    "",
                ]
            )

    if not tme_corr_df.empty:
        top_tme = tme_corr_df.reindex(
            tme_corr_df["subtype_adj_p"].fillna(1.0).sort_values().index
        ).head(15)
        t_rows = [
            [
                _md_escape(r.get("primary_signature", "")),
                _md_escape(r.get("tme_or_confounder", "")),
                _fmt_float(r.get("spearman_rho"), digits=2),
                _fmt_float(r.get("spearman_p")),
                _fmt_float(r.get("subtype_adj_beta"), digits=2),
                _fmt_float(r.get("subtype_adj_p")),
                _fmt_float(r.get("panel_bh_fdr_subtype_adj")),
            ]
            for _, r in top_tme.iterrows()
        ]
        lines.extend(
            [
                "#### 腫瘍免疫微小環境（TME）・増殖スコアとの相関（上位15ペア、`patient_tcga_sarc_tme_correlations.csv`）",
                "",
                _markdown_table(
                    ["主要シグネチャ", "TME/交絡指標", "Spearman ρ", "Spearman p", "サブタイプ調整β", "調整p", "調整FDR"],
                    t_rows,
                ),
                "",
            ]
        )

    return lines


def _build_sl_resistance_report_section(
    sl_audit: dict[str, Any],
    sl_dep_df: pd.DataFrame,
    res_crispr_df: pd.DataFrame,
    res_expr_df: pd.DataFrame,
    *,
    fdr_threshold: float = 0.05,
) -> list[str]:
    """Render Track A synthetic lethality & drug resistance summary in results/report.md."""
    if not sl_audit or sl_audit.get("status") != "completed":
        return []

    thr = float(sl_audit.get("fdr_threshold", fdr_threshold))
    thr_label = f"{thr:g}"
    cohorts = sl_audit.get("cohorts", {})
    pc_sum = sl_audit.get("positive_controls_summary", {})
    exp_comp = sl_audit.get("export_completeness", {})
    n_cfg = sl_audit.get("n_alterations_configured", len(sl_audit.get("genetic_sl", {})))
    n_eval = sl_audit.get(
        "n_alterations_evaluated",
        sum(1 for v in sl_audit.get("genetic_sl", {}).values() if isinstance(v, dict) and v.get("tested")),
    )
    skipped = sl_audit.get("skipped_alterations", [])
    skipped_str = (
        ", ".join(
            f"`{s.get('alteration', '')}` ({s.get('reason', '')})"
            for s in skipped
            if isinstance(s, dict)
        )
        if skipped
        else "なし"
    )
    lines: list[str] = [
        "",
        "### 合成致死・薬剤耐性メカニズム・併用標的候補サマリー（Track A: `sl_resistance`）",
        "",
        (
            f"- 対象コホート: Pan-Sarcoma CRISPR **`n={cohorts.get('n_crispr_pan_sarcoma', 0)}`** / "
            f"PRISM **`n={cohorts.get('n_prism_pan_sarcoma', 0)}`** / "
            f"共通必須遺伝子除外数 `{cohorts.get('n_common_essentials', 0)}` / "
            f"図表: `sl_resistance_summary.png`"
        ),
        (
            f"- **評価バイオマーカー数**: **`{n_eval} / {n_cfg}`**（スキップ: {skipped_str}）"
        ),
        (
            f"- **陽性対照内訳（単一pass/fail判定を廃止）**: 検定 **`{pc_sum.get('n_tested', 0)}/{pc_sum.get('n_expected', 0)}`**、"
            f"未調整方向一致 **`{pc_sum.get('n_direction_concordant_unadj', 0)}/{pc_sum.get('n_tested', 0)}`**"
            f"（`unadj p < 0.05`: **`{pc_sum.get('n_unadj_p_lt_005', 0)}`**）、"
            f"調整後方向一致 **`{pc_sum.get('n_direction_concordant_adj', 0)}/{pc_sum.get('n_tested', 0)}`**"
            f"（`adj p < 0.05`: **`{pc_sum.get('n_adj_p_lt_005', 0)}`**）"
        ),
        f"- **多重検定スコープ（`fdr_scope`）**: {sl_audit.get('fdr_scope_note', '')}",
        f"- **符号規約**: {sl_audit.get('sign_convention', '')}",
    ]

    if exp_comp:
        lines.append(
            f"- **CSV 出力完全性（FDR < {thr_label}）**: "
            f"SL **`{exp_comp.get('sl_total_rows_exported', 0)}`** 行"
            f"（GW有意欠落 `{exp_comp.get('sl_n_missing_gw_sig', '?')}` / 調整後有意 `{exp_comp.get('sl_total_adj_fdr_sig', '?')}` 件・欠落 **`{exp_comp.get('sl_n_missing_adj_sig', '?')}`**）、"
            f"耐性CRISPR **`{exp_comp.get('resistance_crispr_total_rows_exported', 0)}`** 行"
            f"（GW有意 `{exp_comp.get('resistance_crispr_total_gw_fdr_sig', '?')}` 件・欠落 `{exp_comp.get('resistance_crispr_n_missing_gw_sig', '?')}` / "
            f"調整後有意 `{exp_comp.get('resistance_crispr_total_adj_fdr_sig', '?')}` 件・欠落 **`{exp_comp.get('resistance_crispr_n_missing_adj_sig', '?')}`**）、"
            f"発現マーカー **`{exp_comp.get('resistance_expr_total_rows_exported', 0)}`** 行"
            f"（パネル有意 `{exp_comp.get('resistance_expr_total_panel_fdr_sig', '?')}` 件・欠落 `{exp_comp.get('resistance_expr_n_missing_panel_sig', '?')}` / "
            f"調整後有意 `{exp_comp.get('resistance_expr_total_adj_fdr_sig', '?')}` 件・欠落 `{exp_comp.get('resistance_expr_n_missing_adj_sig', '?')}`）"
        )

    coamp = sl_audit.get("coamplification", {}).get("MDM2_amp_vs_CDK4_amp", {})
    if coamp:
        shared_ids = ", ".join(f"`{m}`" for m in coamp.get("shared_model_ids", []))
        lines.append(
            f"- **`MDM2_amp` / `CDK4_amp` 共増幅重複**: "
            f"`MDM2_amp n={coamp.get('n_mdm2', 0)}`, `CDK4_amp n={coamp.get('n_cdk4', 0)}`, "
            f"共有 **`{coamp.get('n_shared', 0)}/{coamp.get('n_union', 0)}`**"
            f"（Jaccard **`{_fmt_float(coamp.get('jaccard'), digits=4)}`**"
            + (f"、共有株: {shared_ids}" if shared_ids else "")
            + "）。両者のシグナルは独立と解釈できない。"
        )
    lines.append("")

    pc_dict = sl_audit.get("positive_controls", {})
    if pc_dict:
        pc_rows: list[list[str]] = []
        for key, info in pc_dict.items():
            if not isinstance(info, dict):
                continue
            ci_str = (
                f"[{_fmt_float(info.get('ci95_low'))}, {_fmt_float(info.get('ci95_high'))}]"
                if info.get("ci95_low") is not None and info.get("ci95_high") is not None
                else "－"
            )
            unadj_dir = "✓" if info.get("direction_concordant_unadj") is True else "✗"
            adj_dir = "✓" if info.get("direction_concordant_adj") is True else ("✗" if info.get("direction_concordant_adj") is False else "－")
            warn_str = "⚠" if info.get("small_sample_hc3_warning") is True else "－"
            pc_rows.append(
                [
                    _md_escape(key),
                    _md_escape(info.get("expected_direction", "")),
                    f"{info.get('n_alt', 0)} / {info.get('n_wt', 0)}",
                    _fmt_float(info.get("mean_diff")),
                    ci_str,
                    f"{unadj_dir} ({_fmt_float(info.get('unadj_p', info.get('welch_p')))})",
                    f"{adj_dir} β={_fmt_float(info.get('adj_beta'))} (p={_fmt_float(info.get('adj_p'))})",
                    f"{_fmt_float(info.get('max_leverage'), digits=3)} {warn_str}",
                ]
            )
        if pc_rows:
            lines.extend(
                [
                    "#### 遺伝的合成致死 陽性対照内訳（`sl_genetic_dependencies.csv`）",
                    "",
                    _markdown_table(
                        ["変異→標的", "期待方向", "n_alt / n_wt", "mean_diff", "95% CI", "未調整方向 (p)", "調整方向 β (p)", "max leverage / HC3注意"],
                        pc_rows,
                    ),
                    "",
                ]
            )

    gen_sl = sl_audit.get("genetic_sl", {})
    if gen_sl:
        g_rows = []
        for alt, info in gen_sl.items():
            if not isinstance(info, dict):
                continue
            gw_sig = info.get("n_gw_fdr_sig", 0)
            gw_non_ce = info.get("n_gw_fdr_sig_non_ce", 0)
            adj_non_ce = info.get("n_adj_fdr_sig_non_ce", 0)
            lev = info.get("max_leverage")
            warn = "⚠" if info.get("small_sample_hc3_warning") is True else "－"
            g_rows.append(
                [
                    _md_escape(alt),
                    f"{info.get('n_alt', 0)} / {info.get('n_wt', 0)}",
                    "実施" if info.get("tested") else f"スキップ ({info.get('skip_reason', '')})",
                    str(gw_sig),
                    str(gw_non_ce),
                    str(adj_non_ce),
                    str(info.get("n_rows_exported", 0)),
                    f"{_fmt_float(lev, digits=3)} {warn}" if lev is not None else "－",
                ]
            )
        lines.extend(
            [
                f"#### 遺伝子変異・増幅層別化の検定サマリー（FDR < {thr_label}、per-alteration BH）",
                "",
                _markdown_table(
                    ["バイオマーカー", "n_alt / n_wt", "状態", f"GW FDR<{thr_label}", f"非CE GW<{thr_label}", f"調整後 非CE<{thr_label}", "CSV出力行", "max leverage / HC3注意"],
                    g_rows,
                ),
                "",
            ]
        )

    qc_sens = sl_audit.get("qc_excluded_sensitivity", {})
    if qc_sens:
        qc_id = qc_sens.get("excluded_model_id", "ACH-001275")
        sl_chg = qc_sens.get("sl_alterations_with_change", {})
        chg_parts = []
        for alt in ("MDM2_amp", "CDK4_amp", "RB1_loss"):
            c = sl_chg.get(alt, {})
            if c:
                chg_parts.append(
                    f"`{alt}` GW {c.get('base_n_gw_fdr_sig', 0)}→{c.get('qc_n_gw_fdr_sig', 0)} / "
                    f"adj {c.get('base_n_adj_fdr_sig', 0)}→{c.get('qc_n_adj_fdr_sig', 0)}"
                )
        dr_chg = qc_sens.get("drug_resistance_affected_drugs", {})
        dr_parts = []
        for d_key, d_info in dr_chg.items():
            if d_info.get("base_crispr_n_adj_fdr_sig") != d_info.get("qc_crispr_n_adj_fdr_sig"):
                dr_parts.append(
                    f"`{d_key}` adj {d_info.get('base_crispr_n_adj_fdr_sig', 0)}→{d_info.get('qc_crispr_n_adj_fdr_sig', 0)}"
                )
        rb1_qc = qc_sens.get("positive_controls_qc_excluded", {}).get("RB1_loss->CDK4", {})
        rb1_str = (
            f" / `RB1_loss→CDK4` `mean_diff={_fmt_float(rb1_qc.get('mean_diff'))}`, `unadj_p={_fmt_float(rb1_qc.get('unadj_p'))}`"
            if rb1_qc
            else ""
        )
        lines.extend(
            [
                f"- **`{qc_id}` QC除外感度分析**: CRISPR包含=`{qc_sens.get('present_in_crispr_pan_sarcoma')}`"
                + (f"（{', '.join(chg_parts)}）" if chg_parts else "")
                + rb1_str
                + (f" / 薬剤耐性変動: {', '.join(dr_parts)}" if dr_parts else ""),
                "",
            ]
        )

    if not res_crispr_df.empty and {"spearman_rho", "bh_fdr_genome_wide", "is_common_essential"}.issubset(res_crispr_df.columns):
        cand_df = res_crispr_df[
            (res_crispr_df["is_common_essential"] == False)  # noqa: E712
            & (res_crispr_df["spearman_rho"] < 0)
            & (res_crispr_df["bh_fdr_genome_wide"] < thr)
        ].sort_values(["bh_fdr_genome_wide", "spearman_rho"])
        if not cand_df.empty:
            top_c = cand_df.head(15)
            min_adj_fdr_c = (
                float(top_c["bh_fdr_subtype_adj"].dropna().min())
                if "bh_fdr_subtype_adj" in top_c.columns and top_c["bh_fdr_subtype_adj"].notna().any()
                else float("nan")
            )
            c_rows = [
                [
                    _md_escape(r.get("screen", "")),
                    _md_escape(r.get("drug_name", "")),
                    _md_escape(r.get("gene", "")),
                    str(int(r["n"])) if pd.notna(r.get("n")) else "－",
                    _fmt_float(r.get("spearman_rho"), digits=2),
                    _fmt_float(r.get("spearman_p")),
                    _fmt_float(r.get("bh_fdr_genome_wide")),
                    _fmt_float(r.get("subtype_adj_p")),
                    _fmt_float(r.get("bh_fdr_subtype_adj")),
                ]
                for _, r in top_c.iterrows()
            ]
            adj_note = (
                f"表示候補の最小 `bh_fdr_subtype_adj = {_fmt_float(min_adj_fdr_c, digits=3)}`（探索的仮説のみ；相乗効果・併用安全性は未検証）。"
                if np.isfinite(min_adj_fdr_c)
                else "探索的仮説のみ；相乗効果・併用安全性は未検証。"
            )
            lines.extend(
                [
                    f"#### 耐性株における副次的感受性・併用標的候補（非CE・ρ<0・GW FDR<{thr_label}、上位15、`resistance_crispr_combinations.csv`）",
                    "",
                    f"> **解釈上の注意（per-drug BH、未調整 vs サブタイプ調整）**: {adj_note}",
                    "",
                    _markdown_table(
                        ["スクリーン", "薬剤", "標的遺伝子", "n", "Spearman ρ", "p", "FDR(GW未調整)", "サブタイプ調整p", "FDR(調整後)"],
                        c_rows,
                    ),
                    "",
                ]
            )

    if not res_expr_df.empty and "bh_fdr_panel" in res_expr_df.columns:
        min_expr_adj = (
            float(res_expr_df["bh_fdr_subtype_adj"].dropna().min())
            if "bh_fdr_subtype_adj" in res_expr_df.columns and res_expr_df["bh_fdr_subtype_adj"].notna().any()
            else float("nan")
        )
        sig_expr = res_expr_df[res_expr_df["bh_fdr_panel"] < thr].sort_values("bh_fdr_panel")
        if not sig_expr.empty:
            e_rows = [
                [
                    _md_escape(r.get("screen", "")),
                    _md_escape(r.get("drug_name", "")),
                    _md_escape(r.get("marker_gene", "")),
                    str(int(r["n"])) if pd.notna(r.get("n")) else "－",
                    _fmt_float(r.get("spearman_rho"), digits=2),
                    _fmt_float(r.get("bh_fdr_panel")),
                    _fmt_float(r.get("subtype_adj_p")),
                    _fmt_float(r.get("bh_fdr_subtype_adj")),
                ]
                for _, r in sig_expr.head(15).iterrows()
            ]
            expr_note = (
                f"全マーカー最小 `bh_fdr_subtype_adj = {_fmt_float(min_expr_adj, digits=4)}`（per-drug BH）。"
                if np.isfinite(min_expr_adj)
                else ""
            )
            lines.extend(
                [
                    f"#### 耐性/感受性 発現マーカー相関（パネル FDR<{thr_label}、上位15、`resistance_expression_markers.csv`）",
                    "",
                    *( [f"> {expr_note}", ""] if expr_note else [] ),
                    _markdown_table(
                        ["スクリーン", "薬剤", "マーカー", "n", "Spearman ρ", "パネルFDR", "サブタイプ調整p", "FDR(調整後)"],
                        e_rows,
                    ),
                    "",
                ]
            )

    return lines


def _build_pediatric_cohort_report_section(
    ped_audit: dict[str, Any],
    pathway_df: pd.DataFrame,
    survival_df: pd.DataFrame,
    tme_corr_df: pd.DataFrame,
) -> list[str]:
    """Render Track C pediatric/AYA TARGET-OS patient cohort summary in results/report.md."""
    if not ped_audit or not ped_audit.get("source_present"):
        return []

    lm = ped_audit.get("load_meta", {})
    age_s = lm.get("age_years_summary", {})
    os_ep = ped_audit.get("endpoint_summary", {}).get("OS", {})
    rank_cmp = ped_audit.get("pathway_rank_vs_tcga_sarc", {})
    tme_cmp = ped_audit.get("tme_concordance_vs_tcga_sarc", {})
    dm_cmp = ped_audit.get("depmap_os_concordance", {})
    models_run = ped_audit.get("survival_models_run", os_ep.get("survival_models_run", 0))

    lines: list[str] = [
        "",
        "### 小児・AYA 骨肉腫コホート照合サマリー（Track C: TARGET GDC `os_target_gdc`）",
        "",
        (
            f"- 解析患者数: **`{lm.get('n_patients_analyzed', 0)}`**"
            f"（分子プロファイル: `{lm.get('molecular_profile_id', 'unknown')}`、"
            f"変換: `{lm.get('expression_transform', 'unknown')}`、図表: `pediatric_target_os_summary.png`）"
        ),
        (
            f"- 年齢分布（`-DAYS_TO_BIRTH / 365.25` 優先復元）: 中央値 **`{_fmt_float(age_s.get('median_years'), digits=2)}歳`**"
            f"（IQR `{_fmt_float(age_s.get('iqr_years'), digits=2)}`、範囲 `{_fmt_float(age_s.get('min_years'), digits=2)}–{_fmt_float(age_s.get('max_years'), digits=2)}歳`、"
            f"`<18歳` **`{age_s.get('n_pediatric_lt18', 0)}/{age_s.get('n_valid', 0)}`** 名、GDC `AGE==18` 検閲復元 `{age_s.get('n_gdc_age18_censored_recovered_via_dtb', 0)}` 名）"
        ),
        f"- **対象範囲**: {ped_audit.get('pediatric_scope_note', '')}",
        f"- **クロスプラットフォーム注意**: {ped_audit.get('cross_platform_note', '')}",
        f"- **バルク純度の限界**: {ped_audit.get('bulk_purity_limitation_note', '')}",
        "",
    ]

    if os_ep:
        n_liv = os_ep.get("n_living", os_ep.get("n_living_total", 0))
        n_liv_t = os_ep.get("n_living_with_time", 0)
        comp = os_ep.get("living_time_completeness")
        comp_str = f"{float(comp) * 100.0:.1f}%" if comp is not None and np.isfinite(float(comp)) else "－"
        min_cens = os_ep.get("min_censored_required", 5)
        min_comp = os_ep.get("min_living_time_completeness_required", 0.5)
        guard_str = (
            f"`n_censored={os_ep.get('n_censored', 0)}`（基準 `>={min_cens}`）、"
            f"`living_time_completeness={comp_str}`（`{n_liv_t}/{n_liv}`、基準 `>={float(min_comp)*100:.0f}%`）、"
            f"`survival_models_run={models_run}`"
        )
        if os_ep.get("censoring_ok"):
            lines.append(
                f"- **OS 生存解析**: `n={os_ep.get('n_valid', 0)}`（イベント `{os_ep.get('n_events', 0)}` / 打ち切り `{os_ep.get('n_censored', 0)}`、{guard_str}）"
            )
        else:
            lines.append(
                f"- **OS 生存解析（打ち切り欠落のため抑制）**: {guard_str}。{os_ep.get('note', '')}"
            )
        lines.append("")

    if rank_cmp.get("tcga_reference_available"):
        lines.append(
            f"- **成人 TCGA-SARC との平均発現ランク相関**: `ρ = {_fmt_float(rank_cmp.get('spearman_rho_mean_expr_rank'), digits=4)}`"
            f"（`p = {_fmt_float(rank_cmp.get('spearman_p_mean_expr_rank'))}`、共有シグネチャ `{rank_cmp.get('n_shared_signatures', 0)}`）"
        )
    if tme_cmp.get("tcga_reference_available"):
        lines.append(
            f"- **TME 相関 vs TCGA-SARC サブタイプ調整β**: `ρ = {_fmt_float(tme_cmp.get('spearman_rho_vs_tcga_adj_beta'), digits=4)}`"
            f"（`p = {_fmt_float(tme_cmp.get('spearman_p_vs_tcga_adj_beta'))}`、符号一致 `{tme_cmp.get('n_sign_concordant', 0)}/{tme_cmp.get('n_pairs_compared', 0)}` = `{_fmt_float(float(tme_cmp.get('sign_concordance_rate', 0.0)) * 100.0, digits=1)}%`）"
        )
    if dm_cmp.get("available"):
        qc_ex = dm_cmp.get("qc_excluded", {})
        all_os = dm_cmp.get("all_os", {})
        stat_unit = dm_cmp.get("statistic_unit", "across_genes_cohort_median")
        stat_note = dm_cmp.get("statistic_unit_note", "")
        lines.extend(
            [
                "",
                f"#### DepMap 骨肉腫細胞株との発現ランク一致（患者重複除去済み、`statistic_unit={stat_unit}`、94共有遺伝子）",
                "",
                *( [f"> **統計単位上の注意**: {stat_note}", ""] if stat_note else [] ),
                _markdown_table(
                    ["ビュー", "TARGET-OS n", "DepMap n", "遺伝子中央値 ρ", "95% CI", "p", "シグネチャ ρ"],
                    [
                        [
                            "qc_excluded（ACH-001275除外）",
                            str(qc_ex.get("n_target_os", 0)),
                            str(qc_ex.get("n_depmap", 0)),
                            _fmt_float(qc_ex.get("spearman_rho"), digits=4),
                            f"[{_fmt_float(qc_ex.get('ci95_low'), digits=4)}, {_fmt_float(qc_ex.get('ci95_high'), digits=4)}]",
                            _fmt_float(qc_ex.get("p")),
                            _fmt_float(qc_ex.get("signature_mean_spearman_rho"), digits=4),
                        ],
                        [
                            "all_os（全株）",
                            str(all_os.get("n_target_os", 0)),
                            str(all_os.get("n_depmap", 0)),
                            _fmt_float(all_os.get("spearman_rho"), digits=4),
                            f"[{_fmt_float(all_os.get('ci95_low'), digits=4)}, {_fmt_float(all_os.get('ci95_high'), digits=4)}]",
                            _fmt_float(all_os.get("p")),
                            _fmt_float(all_os.get("signature_mean_spearman_rho"), digits=4),
                        ],
                    ],
                ),
                "",
            ]
        )

    if not survival_df.empty:
        sv_ev = survival_df[survival_df["status"] == "evaluated"]
        if not sv_ev.empty:
            s_rows = [
                [
                    _md_escape(r.get("signature", "")),
                    f"{int(r.get('n_events', 0))}/{int(r.get('n_patients', 0))}",
                    _fmt_float(r.get("logrank_p")),
                    _fmt_float(r.get("uni_hr"), digits=2),
                    _fmt_float(r.get("adj_hr"), digits=2),
                    _fmt_float(r.get("adj_p")),
                    _fmt_float(r.get("panel_bh_fdr_adj")),
                ]
                for _, r in sv_ev.iterrows()
                if pd.notna(r.get("n_patients")) and pd.notna(r.get("n_events"))
            ]
            if s_rows:
                lines.extend(
                    [
                        "#### TARGET-OS 生存解析（`pediatric_target_os_survival.csv`）",
                        "",
                        _markdown_table(
                            ["シグネチャ", "イベント/n", "Log-rank p", "単変量HR", "調整HR", "調整p", "調整FDR"],
                            s_rows,
                        ),
                        "",
                    ]
                )
        elif {"vital_status_diff_z_dec_vs_liv", "vital_status_panel_bh_fdr"}.issubset(survival_df.columns):
            vs_df = survival_df.dropna(subset=["vital_status_diff_z_dec_vs_liv"]).sort_values(
                "vital_status_welch_p"
            )
            if not vs_df.empty:
                v_rows = [
                    [
                        _md_escape(r.get("signature", "")),
                        _md_escape(r.get("signature_group", "")),
                        _fmt_float(r.get("vital_status_diff_z_dec_vs_liv"), digits=2),
                        _fmt_float(r.get("vital_status_welch_p")),
                        _fmt_float(r.get("vital_status_panel_bh_fdr")),
                    ]
                    for _, r in vs_df.head(10).iterrows()
                ]
                lines.extend(
                    [
                        "#### 探索的バイナリ生死比較（追跡期間調整なし・上位10、`pediatric_target_os_survival.csv`）",
                        "",
                        _markdown_table(
                            ["シグネチャ", "グループ", "Deceased-Living z差", "Welch p", "パネルFDR"],
                            v_rows,
                        ),
                        "",
                    ]
                )

    if not tme_corr_df.empty and "panel_bh_fdr_spearman" in tme_corr_df.columns:
        sig_tme = tme_corr_df.sort_values("panel_bh_fdr_spearman").head(10)
        t_rows = [
            [
                _md_escape(r.get("primary_signature", "")),
                _md_escape(r.get("tme_or_confounder", "")),
                _fmt_float(r.get("spearman_rho"), digits=2),
                _fmt_float(r.get("panel_bh_fdr_spearman")),
                _fmt_float(r.get("tcga_sarc_subtype_adj_beta"), digits=2),
                "✓" if r.get("sign_concordant_vs_tcga_adj_beta") is True else "－",
            ]
            for _, r in sig_tme.iterrows()
        ]
        lines.extend(
            [
                "#### TARGET-OS TME・増殖スコア相関（上位10、`pediatric_target_os_tme_correlations.csv`）",
                "",
                _markdown_table(
                    ["主要シグネチャ", "TME/交絡指標", "TARGET-OS ρ", "パネルFDR", "TCGA調整β", "符号一致"],
                    t_rows,
                ),
                "",
            ]
        )

    return lines


def _build_scrna_dissection_report_section(
    scrna_audit: dict[str, Any],
    origin_df: pd.DataFrame,
    tme_df: pd.DataFrame,
) -> list[str]:
    """Render Item 3 scRNA-seq Malignant-vs-TME dissection & TME-stripping summary."""
    if not scrna_audit or not scrna_audit.get("source_present"):
        return []

    cohorts_info = scrna_audit.get("cohorts", {})
    tme_meta = scrna_audit.get("tme_domain_shift", {})
    tme_cohorts = tme_meta.get("cohorts", {})

    def _fmt_f(val: Any, digits: int = 3) -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "－"
        try:
            return f"{float(val):.{digits}f}"
        except (TypeError, ValueError):
            return "－"

    def _fmt_p(val: Any) -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "－"
        fv = float(val)
        return f"{fv:.2e}" if fv < 1e-3 else f"{fv:.4f}"

    lines: list[str] = [
        "",
        "### 単一細胞 RNA-seq（scRNA-seq）による悪性細胞 vs 微小環境（TME）分離・TME 除去ドメインシフト解析",
        "",
        "> **位置づけ（Research Use Only）**: 本解析は公開患者 scRNA-seq データ（`GSE131309` 滑膜肉腫・著者アノテーション、`GSE152048` 骨肉腫・**マーカー推定アノテーション**）を用いた探索的解析です。細胞単位の疑似反復（pseudoreplication）を排除するため、**全統計検定は `patient × cell_type` の raw count 合算擬似バルク（`log2(CP10K+1)`）単位**（最小細胞数閾値 `n_cells >= "
        + str(scrna_audit.get("min_cells_per_group", 5))
        + "`）および患者対応 Wilcoxon 符号順位検定（コホート内 BH-FDR 補正）で実施しています（図表: `scrna_dissection_summary.png`）。",
        "",
        "#### コホート概要・アノテーション区分",
        "",
        "| コホート | 疾患 / プラットフォーム | ソーティング | `annotation_source` | 患者数 (検体数) | 解析細胞数 | 採用 `patient×cell_type` 群 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for cname in sorted(cohorts_info.keys()):
        ci = cohorts_info[cname]
        n_pat = ci.get("n_unique_patients", ci.get("n_patients", 0))
        n_spec = ci.get("n_specimens", n_pat)
        n_cells = ci.get("n_cells_matched", ci.get("n_cells_qc_kept", 0))
        disease = "滑膜肉腫 (SS)" if "SS" in cname else "骨肉腫 (OS)"
        lines.append(
            f"| `{cname}` | {disease} / `{ci.get('platform', '')}` | `{ci.get('sorting_protocol', '')}` "
            f"| **`{ci.get('annotation_source', '')}`** | {n_pat} ({n_spec}) | {n_cells:,} | {ci.get('n_kept_patient_ct_groups', 0)} |"
        )

    lines.extend(
        [
            "",
            "- **アノテーション信頼度と検出力の留意点**: `GSE131309`（Jerby-Arnon *Nat Med* 2021）は著者公開ラベル（`author_annotated`）ですが、`SyS11`/`SyS11.met` および `SyS12`/`SyS12pt` は同一患者由来のため患者単位で統合し重複投入を防いでいます。`GSE152048`（Zhou *Nat Commun* 2020、骨肉腫 4 例）は著者ラベル非添付のため正規マーカーモジュールスコアによる **`marker_inferred`**（探索的参考値）です。また `GSE131309` Smart-seq2 の `Malignant vs CAF`（対応 `n=3`、最小可能 p=`0.25`）や `Malignant vs Endothelial`（`n=2`、最小可能 p=`0.50`）、`GSE131309` 10x（`n=3`）・`GSE152048`（`n=4`）は検出力が限定的であり、非有意＝同等とは解釈できません。",
            "- **遺伝子エイリアス厳格管理**: `PVRL3` → `NECTIN3`、`AMID`/`FSP1` → `AIFM2` のみ統合。`SLA`（Src-like adaptor）は `SEPSECS` と別遺伝子の誤統合を避けるためマッピング除外。",
            "",
            "#### 1. `GPX4`・フェロトーシス/セレノシステイン軸 & 主要表面標的の細胞種由来（`scrna_target_origin_audit.csv`）",
            "",
        ]
    )

    if not origin_df.empty:
        ss2_orig = origin_df[origin_df["cohort"] == "GSE131309_SS_SmartSeq2"]
        focus_genes = [
            "GPX4", "TXNRD1", "FXN", "SEPSECS", "PSTK", "AIFM2", "SLC7A11",
            "PRAME", "ADAM12", "LRRC15", "FAP", "CD248", "CD276", "FZD10",
            "CSPG4", "MCAM", "GPC3", "ROR1", "ROR2", "B4GALNT1", "FGFR4",
        ]
        if not ss2_orig.empty:
            lines.extend(
                [
                    "**GSE131309 Smart-seq2（`author_annotated`）患者対応比較サマリー（`Malignant vs Macrophage` および `Malignant vs CAF`）**:",
                    "",
                    "| 遺伝子 | 区分 | 優位区画 | Mal vs Mac `n` | Mal | Mac | Δ(Mal-Mac) | FDR (BH) | Mal vs CAF `n` | Mal | CAF | Δ(Mal-CAF) |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for g in focus_genes:
                gdf = ss2_orig[ss2_orig["gene"] == g]
                if gdf.empty:
                    continue
                grp = str(gdf["gene_group"].iloc[0])
                dom = str(gdf["dominant_compartment"].iloc[0])
                mac_r = gdf[gdf["contrast"] == "Malignant_vs_Macrophage"]
                caf_r = gdf[gdf["contrast"] == "Malignant_vs_CAF"]
                mac_n = int(mac_r["n_patients_paired"].iloc[0]) if not mac_r.empty else 0
                mac_m = _fmt_f(mac_r["mean_log2_cp10k_malignant"].iloc[0], 2) if not mac_r.empty else "－"
                mac_t = _fmt_f(mac_r["mean_log2_cp10k_tme"].iloc[0], 2) if not mac_r.empty else "－"
                mac_d = f"{float(mac_r['mean_diff_mal_minus_tme'].iloc[0]):+.2f}" if not mac_r.empty else "－"
                mac_q = _fmt_p(mac_r["fdr_bh"].iloc[0]) if not mac_r.empty else "－"
                caf_n = int(caf_r["n_patients_paired"].iloc[0]) if not caf_r.empty else 0
                caf_m = _fmt_f(caf_r["mean_log2_cp10k_malignant"].iloc[0], 2) if not caf_r.empty else "－"
                caf_t = _fmt_f(caf_r["mean_log2_cp10k_tme"].iloc[0], 2) if not caf_r.empty else "－"
                caf_d = f"{float(caf_r['mean_diff_mal_minus_tme'].iloc[0]):+.2f}" if not caf_r.empty else "－"
                lines.append(
                    f"| `{g}` | `{grp}` | `{dom}` | {mac_n} | {mac_m} | {mac_t} | {mac_d} | {mac_q} | {caf_n} | {caf_m} | {caf_t} | {caf_d} |"
                )
            lines.append("")

        lines.extend(
            [
                "- **`GPX4` の由来結論（バルク TCGA 相関の解消）**: `GPX4` は悪性細胞固有でもマクロファージ単独でもなく、**悪性細胞と TME（マクロファージ・CAF・血管内皮）の双方で高率に検出される共有発現（`shared_malignant_and_tme`）**でした（SS2: Mal `1.28` vs Mac `1.25`, `n=9`, `p=0.820`; 10x: Mal `2.59` vs Mac `2.79`, `n=3`; OS 10x `marker_inferred`: Mal `2.61` vs Mac `2.99`, `n=4`）。したがって、バルク腫瘍での `GPX4`–マクロファージ相関はマクロファージの真の `GPX4` 発現を一部反映する一方、悪性細胞内 `GPX4` も広く保持されていることを示します（全身 `GPX4` 阻害時は TME/正常臓器影響に留意が必要）。",
                "- **`ADAM12` の由来結論（Pillar 1 との直交整合）**: `ADAM12` は 3 コホートすべてで **CAF 側が優位**（SS2: CAF `0.84` vs Mal `0.58`; SS 10x unsorted: CAF `0.60` vs Mal `0.09`; OS 10x `marker_inferred`: CAF `0.54` vs Mal `0.43`）であり、Pillar 1 の `caf_stroma_enriched` / `cart_tumor_intrinsic_screen_pass=False` 判定を単一細胞解像度で裏付けました。",
                "- **その他主要表面標的**: **`PRAME`** は滑膜肉腫の両コホートで最も明確な悪性細胞特異的発現を示した一方（SS2 Mal `1.58` vs Mac `0.15`, FDR=`0.0246`）、`CD248`・`CSPG4`・`MCAM`・`GPC3`・`FAP` は CAF/血管内皮優位、`CD276` は悪性細胞・CAF・血管内皮・マクロファージに広範発現でした。",
                "",
            ]
        )

    lines.extend(
        [
            "#### 2. TME 除去ドメインシフト試験（`GSE131309` Full-Tumor vs Malignant-Only、`scrna_tme_domain_shift.csv`）",
            "",
        ]
    )
    if not tme_df.empty and tme_cohorts:
        lines.extend(
            [
                f"- **分類器学習データ**: {', '.join(tme_meta.get('training_cohorts', []))} 原発腫瘍 `n={tme_meta.get('training_n_samples', 0)}` 例（**scRNA データ学習露出ゼロ**、`stateless_per_sample_zscore` + L2 ロジスティック回帰 `C=0.1`、コサイン距離基準）。",
                "",
                "| コホート / サブセット | ソーティング | 共通遺伝子数 | `n` 対 | 平均 TME 比率 | Full `p_SS` → Mal `p_SS` (Wilcoxon p) | Full 予測 SS → Mal 予測 SS | Full→Mal DepMap SS コサイン距離 (Δ, p) |",
                "| --- | --- | ---: | ---: | ---: | --- | --- | --- |",
            ]
        )
        for cname in sorted(tme_cohorts.keys()):
            cblk = tme_cohorts[cname]
            keys = ["primary_patient_dedup", "all_specimens"] if "primary_patient_dedup" in cblk else ["all_specimens"]
            for k in keys:
                s = cblk[k]
                lines.append(
                    f"| `{s.get('label', cname)}` | `{s.get('sorting_protocol', '')}` | {s.get('n_overlap_genes', 0)} | {s.get('n_pairs', 0)} "
                    f"| {_fmt_f(s.get('mean_tme_fraction'), 3)} "
                    f"| {_fmt_f(s.get('mean_full_p_SS'), 3)} → **{_fmt_f(s.get('mean_mal_p_SS'), 3)}** ({_fmt_p(s.get('p_wilcoxon_p_SS'))}) "
                    f"| {_fmt_f(s.get('full_frac_pred_SS'), 2)} → {_fmt_f(s.get('mal_frac_pred_SS'), 2)} "
                    f"| {_fmt_f(s.get('mean_full_depmap_ss_cos_dist'), 3)} → **{_fmt_f(s.get('mean_mal_depmap_ss_cos_dist'), 3)}** "
                    f"({float(s.get('mean_delta_depmap_ss_cos_dist', 0.0)):+.3f}, {_fmt_p(s.get('p_wilcoxon_depmap_ss_cos_dist'))}) |"
                )
        lines.extend(
            [
                "",
                "- **解釈と実験プロトコル上の注意**: Smart-seq2（`CD45_FACS_sorted`、TME 比率約 37%）では TME 除去により全患者（9/9 原発患者、11/11 全検体）で `p_SS` が劇的に上昇し DepMap 滑膜肉腫細胞株重心へ有意に接近しました（`p=0.0039` / `0.00098`）。一方、`unsorted` 10x 3'（`n=3`、TME 比率約 9%）では変化幅は穏やかですが、全 3 例で `p_SS` 上昇・DepMap SS 重心距離短縮の同一方向を示しました（`2/3 → 3/3` 予測 SS、最小可能 p=`0.25`）。Smart-seq2 の大きなシフト幅は `CD45+` 分画濃縮による高い TME 比率が影響している点に留意が必要です。",
                "",
            ]
        )
    else:
        lines.append("- TME 除去ドメインシフト試験: 参照分類器バンドル未配置のためスキップ。")
        lines.append("")

    return lines


def _build_therapeutic_window_report_section(
    tw_audit: dict[str, Any],
    dep_df: pd.DataFrame,
    surf_df: pd.DataFrame,
) -> list[str]:
    """Render Pillar 1 GTEx v10 + HPA therapeutic window & ADC/CAR-T surfaceome summary."""
    if not tw_audit:
        return []

    part_a = tw_audit.get("part_a_summary", {})
    part_b = tw_audit.get("part_b_summary", {})
    hpa_info = tw_audit.get("hpa", {})
    gtex_info = tw_audit.get("gtex_v10", {})
    qc_info = tw_audit.get("depmap_qc", {})
    pc_info = tw_audit.get("patient_cohorts", {})
    pos_ctrl = part_b.get("positive_controls", {})
    gpx4_info = part_a.get("gpx4_vital_organ_risk", {})
    surf_counts = hpa_info.get("surfaceome_counts", {})
    comp_counts = part_b.get("compartment_counts", {})
    tcga_comp_counts = part_b.get("tcga_compartment_counts", {})
    os_comp_counts = part_b.get("target_os_compartment_counts", {})
    mod_counts = part_b.get("antigen_modality_counts", {})
    dep_tiers = part_a.get("window_tier_counts", {})
    dep_tiers_strict = part_a.get("window_tier_strict_ihc_counts", {})
    surf_tiers = part_b.get("window_tier_counts", {})
    surf_tiers_strict = part_b.get("window_tier_strict_ihc_counts", {})

    def _fmt_counts(counts: dict[str, Any]) -> str:
        if not counts:
            return "－"
        return ", ".join(f"`{k}={v}`" for k, v in counts.items())

    lines: list[str] = [
        "",
        "### 正常臓器治療ウィンドウ・ADC/CAR-T 表面標的解析（Pillar 1: GTEx v10 + HPA）",
        "",
        "> **位置づけ（Research Use Only）**: 本解析は公開正常組織参照データ（GTEx v10 バルク/細胞種別中央値 TPM・HPA 正常組織 IHC・HPA 細胞内局在）と腫瘍発現の探索的比較です。臨床安全性や臓器毒性の不在を証明するものではありません（図表: `therapeutic_window_summary.png`）。",
        "",
        f"- **GTEx v10**: `{gtex_info.get('n_genes', 0):,}` 遺伝子 × `{gtex_info.get('n_tissues_total', 0)}` 組織/細胞種（重要臓器 9 系統・23 バルク組織＋`Liver_Hepatocyte`/`Pancreas_Islets` 等の細胞種別参照；培養細胞株 2 列除外）",
        (
            f"- **HPA 厳格表面プロテオーム**: `{surf_counts.get('total_strict_surfaceome', 0):,}` 遺伝子"
            f"（`validated_plasma_membrane={surf_counts.get('validated_plasma_membrane', 0):,}`、"
            f"`predicted_membrane_only={surf_counts.get('predicted_membrane_only', 0):,}`、"
            f"厳格除外 `uncertain_pm_only={surf_counts.get('uncertain_pm_only', 0):,}`）"
        ),
        f"- **HPA 局在信頼度ポリシー**: {hpa_info.get('pm_reliability_policy', 'HPA `Uncertain` は `validated_plasma_membrane` から厳格に除外（`Enhanced`/`Supported`/`Approved` のみ採用）。')}",
        f"- **DepMap QC**: 8 サブタイプ重複除去後 **`n={qc_info.get('n_unique_sarcoma_models_dedup', 0)}`** 株（`ACH-001275` 骨肉腫除外=`{qc_info.get('ach_001275_excluded_from_os', False)}`）",
        (
            f"- **患者コホート**: TCGA-SARC `n={pc_info.get('tcga_sarc', {}).get('n_patients', 0)}`（Desmoid 除外 `{pc_info.get('tcga_sarc', {}).get('n_excluded_non_sarcoma_desmoid', 0)}` 例、"
            f"`{pc_info.get('tcga_sarc', {}).get('expression_unit', 'log2(RSEM+1)')}`）、"
            f"TARGET-OS `n={pc_info.get('target_os', {}).get('n_patients', 0)}`（`{pc_info.get('target_os', {}).get('expression_unit', 'log2(TPM+1)')}`）"
        ),
        "",
        "#### Part A: 主要依存標的・セレノシステイン軸 vs GTEx v10 重要臓器・HPA 正常 IHC（`therapeutic_window_dependencies.csv`）",
        "",
        (
            f"- 評価標的数: **`{part_a.get('n_dependencies_evaluated', 0)}`** 遺伝子"
            f"（キュレーション主要標的 `{part_a.get('n_curated_key_dependencies', 0)}` ＋サブタイプ上位非共通必須ヒット）、"
            f"標準ティア: {_fmt_counts(dep_tiers)} / 厳格 IHC ティア（`therapeutic_window_tier_strict_ihc`、`Enhanced`/`Supported` のみ）: {_fmt_counts(dep_tiers_strict)}"
        ),
        (
            f"- **IHC 未測定・部分カバレッジ（`partial_ihc_coverage`）の扱い（厳守）**: "
            f"**IHC 未測定: `{part_a.get('n_ihc_missing', 0)}` 遺伝子** / **`partial_ihc_coverage=True`: `{part_a.get('n_partial_ihc_coverage', 0)}` 遺伝子**。"
            f"HPA 正常組織 IHC が未測定（`missing` / `unmeasured`）または部分測定（`< {hpa_info.get('min_ihc_organs_for_favorable', 6)}` 重要臓器、または主要 5 臓器 `Brain`/`Heart`/`Kidney`/`Liver`/`Lung` 欠損）の遺伝子は、"
            "**決して安全（`Not detected` / `Favorable`）とはみなしません**（最低でも `Moderate_Caution`）。また末梢神経（`Nerve_Tibial`）は HPA IHC 非収載、`Whole Blood` は骨髄（`Bone_marrow_proxy`）で代替しています。"
        ),
    ]

    if gpx4_info:
        lines.append(
            f"- **`GPX4` 重要臓器リスク**: `{gpx4_info.get('therapeutic_window_tier', '')}` — "
            f"最大 **`{_fmt_float(gpx4_info.get('vital_max_tpm'), digits=2)} TPM`**（`{gpx4_info.get('vital_max_organ', '')}`）、"
            f"重要臓器中央値 `{_fmt_float(gpx4_info.get('vital_median_tpm'), digits=2)} TPM`、"
            f"肝細胞 `{_fmt_float(gpx4_info.get('liver_hepatocyte_tpm'), digits=2)}` / 膵島 `{_fmt_float(gpx4_info.get('pancreas_islets_tpm'), digits=2)}` TPM、"
            f"HPA IHC `{gpx4_info.get('hpa_vital_max_level', '')}`（信頼度 `{gpx4_info.get('hpa_vital_max_reliability', '')}`）"
        )

    for cav in part_a.get("biological_caveats", []):
        lines.append(f"- **生物学的注意（`FXN` 等）**: {cav}")

    if not dep_df.empty:
        curated_df = (
            dep_df[dep_df["is_curated_key_dependency"].fillna(False).astype(bool)]
            if "is_curated_key_dependency" in dep_df.columns
            else dep_df
        )
        if not curated_df.empty:
            dep_rows = [
                [
                    _md_escape(r.get("gene_symbol", "")),
                    _fmt_float(r.get("vital_max_tpm"), digits=2),
                    _md_escape(r.get("vital_max_organ", "")),
                    _fmt_float(r.get("vital_median_tpm"), digits=2),
                    _fmt_float(r.get("gtex_liver_hepatocyte_tpm"), digits=2),
                    _fmt_float(r.get("gtex_pancreas_islets_tpm"), digits=2),
                    _md_escape(r.get("hpa_vital_max_level", "")),
                    _md_escape(r.get("hpa_vital_max_reliability", "")),
                    "⚠" if bool(r.get("partial_ihc_coverage", False)) else "－",
                    _md_escape(r.get("therapeutic_window_tier", "")),
                    _md_escape(r.get("therapeutic_window_tier_strict_ihc", r.get("therapeutic_window_tier", ""))),
                ]
                for _, r in curated_df.iterrows()
            ]
            lines.extend(
                [
                    "",
                    "##### キュレーション主要標的（`GPX4`・セレノシステイン軸・`EMC2`/`MMGT1`・融合関連・`MDM2`/`CDK4`）",
                    "",
                    _markdown_table(
                        [
                            "遺伝子",
                            "最大TPM",
                            "最大臓器",
                            "中央値TPM",
                            "肝細胞TPM",
                            "膵島TPM",
                            "HPA IHC",
                            "信頼度",
                            "部分IHC",
                            "標準ティア",
                            "厳格IHCティア",
                        ],
                        dep_rows,
                    ),
                ]
            )

        extra_df = (
            dep_df[~dep_df["is_curated_key_dependency"].fillna(False).astype(bool)]
            if "is_curated_key_dependency" in dep_df.columns
            else pd.DataFrame()
        )
        if not extra_df.empty:
            ex_rows = [
                [
                    _md_escape(r.get("gene_symbol", "")),
                    _md_escape(r.get("source_tags", "")),
                    _fmt_float(r.get("vital_max_tpm"), digits=2),
                    _md_escape(r.get("vital_max_organ", "")),
                    _md_escape(r.get("hpa_vital_max_level", "")),
                    _md_escape(r.get("hpa_vital_max_reliability", "")),
                    "⚠" if bool(r.get("partial_ihc_coverage", False)) else "－",
                    _md_escape(r.get("therapeutic_window_tier", "")),
                    _md_escape(r.get("therapeutic_window_tier_strict_ihc", r.get("therapeutic_window_tier", ""))),
                ]
                for _, r in extra_df.head(10).iterrows()
            ]
            lines.extend(
                [
                    "",
                    "##### サブタイプ上位非共通必須依存ヒット（抜粋最大10件）",
                    "",
                    _markdown_table(
                        ["遺伝子", "抽出元", "最大TPM", "最大臓器", "HPA IHC", "信頼度", "部分IHC", "標準ティア", "厳格IHCティア"],
                        ex_rows,
                    ),
                ]
            )

    rec_rate = float(pos_ctrl.get("strict_hpa_recovery_rate", 0.0)) * 100.0
    not_hpa = pos_ctrl.get("not_in_strict_hpa_surfaceome", [])
    not_hpa_str = ", ".join(f"`{g}`" for g in not_hpa) if not_hpa else "なし"
    lines.extend(
        [
            "",
            "#### Part B: ADC/CAR-T 表面標的プロテオーム・患者コンパートメント分離（`surfaceome_adc_cart_targets.csv`）",
            "",
            (
                f"- スクリーニング母数: **`{part_b.get('n_genome_wide_surfaceome_screened', 0):,}`** 遺伝子 → "
                f"報告候補 **`{part_b.get('n_reported_candidates', 0)}`** 件"
                f"（パネル収載 `patient_measured={part_b.get('n_patient_measured', 0)}`、"
                f"対応サブタイプ発現 `patient_expressed_in_matched_subtype={part_b.get('n_patient_expressed_in_matched_subtype', 0)}`）"
            ),
            (
                f"- モダリティ分類（`antigen_modality_class`）: {_fmt_counts(mod_counts)} / "
                f"一次計算スクリーニング通過（`extracellular_access_verified=False` のため臨床適格ではない）: "
                f"`adc_primary_screen_pass={part_b.get('n_adc_primary_pass', 0)}` "
                f"（うち `n_adc_pass_patient_unmeasured={part_b.get('n_adc_pass_patient_unmeasured', 0)}`, "
                f"`n_adc_pass_ihc_unmeasured={part_b.get('n_adc_pass_ihc_unmeasured', 0)}`）、"
                f"`cart_primary_screen_pass={part_b.get('n_cart_primary_pass', 0)}`、"
                f"`cart_tumor_intrinsic_screen_pass={part_b.get('n_cart_tumor_intrinsic_pass', 0)}`"
            ),
            (
                "- **CAR-T 一次通過の解釈注意**: `ADAM12` は `caf_stroma_enriched`（間質/CAF 関連）であるため "
                "`cart_primary_screen_pass=True` であっても **`cart_tumor_intrinsic_screen_pass=False`** です（直接の腫瘍細胞内在性 CAR-T 標的ではありません）。"
                f"また、DepMap に専用対応サブタイプが存在しない TCGA-SARC `MFS` は **`pan_sarcoma_proxy_for_MFS`**（`{part_b.get('n_mfs_pan_sarcoma_proxy_rows', 0)}` 行）を使用しています。"
            ),
            f"- 主コンパートメント分類: {_fmt_counts(comp_counts)}",
            f"- `tcga_compartment_class`: {_fmt_counts(tcga_comp_counts)}",
            f"- `target_os_compartment_class`: {_fmt_counts(os_comp_counts)}",
            f"- 標準ティア: {_fmt_counts(surf_tiers)} / 厳格 IHC ティア（`therapeutic_window_tier_strict_ihc`）: {_fmt_counts(surf_tiers_strict)}",
            (
                f"- **臨床陽性対照リカバリ**: **`{pos_ctrl.get('n_in_strict_hpa_surfaceome', 0)} / {pos_ctrl.get('n_total', 0)}`**"
                f"（**`{rec_rate:.1f}%`**、`validated_plasma_membrane={pos_ctrl.get('n_validated_plasma_membrane', 0)}`、"
                f"`predicted_membrane_only={pos_ctrl.get('n_predicted_membrane_only', 0)}`、"
                f"`canonical_surface_antigen={pos_ctrl.get('n_canonical_surface_antigen', 0)}`、"
                f"`adc_primary_screen_pass={pos_ctrl.get('n_adc_primary_pass', 0)}`, "
                f"`cart_primary_screen_pass={pos_ctrl.get('n_cart_primary_pass', 0)}`, "
                f"`cart_tumor_intrinsic_screen_pass={pos_ctrl.get('n_cart_tumor_intrinsic_pass', 0)}`；HPA 膜注釈外: {not_hpa_str}）"
            ),
            "",
            f"> **クロスプラットフォーム単位整合ルール（重要）**: {pc_info.get('cross_platform_rule', 'TCGA-SARC の RSEM 生値から GTEx v10 TPM 生値を差し引く比較は一切行っていません。')} {part_b.get('expression_ratio_note', '')}",
            "",
        ]
    )

    for cav in part_b.get("biological_caveats", []):
        lines.append(f"- **解釈上の注意**: {cav}")

    if not surf_df.empty and "compartment_class" in surf_df.columns:
        measured_mask = (
            surf_df["patient_measured"].fillna(False).astype(bool)
            if "patient_measured" in surf_df.columns
            else pd.Series(True, index=surf_df.index)
        )
        tier_rank = {"Favorable": 0, "Moderate_Caution": 1, "High_Vital_Organ_Risk": 2}
        ratio_col = "depmap_best_subtype_log2_tpm_p1_diff_vs_vital_max"

        # Separate canonical primary-screen-pass putative_tumor_intrinsic candidates vs noncanonical/unconfirmed.
        ti_df = surf_df[measured_mask & (surf_df["compartment_class"] == "putative_tumor_intrinsic")].copy()
        if not ti_df.empty:
            ti_df["_adc_rank"] = (~ti_df.get("adc_primary_screen_pass", pd.Series(False, index=ti_df.index)).fillna(False).astype(bool)).astype(int)
            ti_df["_tr"] = ti_df["therapeutic_window_tier"].map(tier_rank).fillna(3)
            ti_df = ti_df.sort_values(
                ["_adc_rank", "_tr", ratio_col] if ratio_col in ti_df.columns else ["_adc_rank", "_tr"],
                ascending=[True, True, False] if ratio_col in ti_df.columns else [True, True],
            ).head(12)
            ti_rows = [
                [
                    _md_escape(r.get("gene_symbol", "")),
                    _md_escape(r.get("depmap_best_subtype", "")),
                    _fmt_float(r.get(ratio_col), digits=2),
                    _fmt_float(r.get("vital_max_tpm"), digits=2),
                    _md_escape(r.get("antigen_modality_class", "")),
                    "✓" if bool(r.get("adc_primary_screen_pass", False)) else "－",
                    "✓" if bool(r.get("cart_primary_screen_pass", False)) else "－",
                    "✓" if bool(r.get("cart_tumor_intrinsic_screen_pass", False)) else "－",
                    _md_escape(r.get("tcga_compartment_class", "")),
                    _md_escape(r.get("target_os_compartment_class", "")),
                    _md_escape(r.get("therapeutic_window_tier", "")),
                    _md_escape(r.get("therapeutic_window_tier_strict_ihc", r.get("therapeutic_window_tier", ""))),
                ]
                for _, r in ti_df.iterrows()
            ]
            lines.extend(
                [
                    "",
                    "##### 上位 `putative_tumor_intrinsic` 候補（`adc_primary_screen_pass` 優先・最大12件）",
                    "",
                    _markdown_table(
                        [
                            "遺伝子",
                            "最良サブタイプ",
                            "log2_tpm_p1_diff*",
                            "最大TPM",
                            "モダリティ分類",
                            "ADC一次通過",
                            "CAR-T一次通過",
                            "CAR-T腫瘍内在通過",
                            "TCGA分類",
                            "OS分類",
                            "標準ティア",
                            "厳格IHCティア",
                        ],
                        ti_rows,
                    ),
                    "",
                    "> `*` `log2_tpm_p1_diff` は同一単位 `log2(TPM_tumor+1) - log2(TPM_normal+1)` の疑似カウント発現比であり、統計的発現変動解析（DE fold change）ではありません。全候補とも `extracellular_access_verified=False`（一次計算スクリーニング段階）であり、抗体・CAR-T 開発前に独立した細胞外ドメインのトポロジーおよびエピトープ検証が必須です。",
                    "> **非正規/細胞内注記**: `CEP55`/`SOX11` は HPA 局在が `Uncertain` のため `validated_plasma_membrane` および正規抗体標的から除外されています。`RAPSN`/`HMMR`/`PRAME` も `noncanonical_or_intracellular`（`adc_primary_screen_pass=False`, `cart_primary_screen_pass=False`, `cart_tumor_intrinsic_screen_pass=False`）として分離しています（ただし `PRAME` は細胞外エピトープ報告 **PubMed 29029482** とペプチド-HLA 標的化に関する文献注記 `special_literature_epitope_note` を保持し、検証済み ADC/CAR-T 標的とは扱いません）。",
                ]
            )

        caf_df = surf_df[measured_mask & (surf_df["compartment_class"] == "caf_stroma_enriched")].copy()
        if not caf_df.empty:
            caf_df = caf_df.sort_values("tcga_sarc_rho_caf", ascending=False).head(12)
            caf_rows = [
                [
                    _md_escape(r.get("gene_symbol", "")),
                    _md_escape(r.get("depmap_best_subtype", "")),
                    _fmt_float(r.get("tcga_sarc_rho_caf"), digits=2),
                    _fmt_float(r.get("target_os_rho_caf"), digits=2),
                    _fmt_float(r.get("vital_max_tpm"), digits=2),
                    _md_escape(r.get("antigen_modality_class", "")),
                    "✓" if bool(r.get("adc_primary_screen_pass", False)) else "－",
                    "✓" if bool(r.get("cart_primary_screen_pass", False)) else "－",
                    "✓" if bool(r.get("cart_tumor_intrinsic_screen_pass", False)) else "－",
                    _md_escape(r.get("therapeutic_window_tier", "")),
                    _md_escape(r.get("therapeutic_window_tier_strict_ihc", r.get("therapeutic_window_tier", ""))),
                    "✓" if bool(r.get("is_clinical_positive_control", False)) else "－",
                ]
                for _, r in caf_df.iterrows()
            ]
            lines.extend(
                [
                    "",
                    "##### 上位 `caf_stroma_enriched` 候補（`TCGA ρ_CAF` 降順・最大12件）",
                    "",
                    _markdown_table(
                        [
                            "遺伝子",
                            "最良サブタイプ",
                            "TCGA ρ_CAF",
                            "TARGET ρ_CAF",
                            "最大TPM",
                            "モダリティ分類",
                            "ADC一次通過",
                            "CAR-T一次通過",
                            "CAR-T腫瘍内在通過",
                            "標準ティア",
                            "厳格IHCティア",
                            "臨床陽性対照",
                        ],
                        caf_rows,
                    ),
                ]
            )

        pc_df = (
            surf_df[surf_df["is_clinical_positive_control"].fillna(False).astype(bool)].copy()
            if "is_clinical_positive_control" in surf_df.columns
            else pd.DataFrame()
        )
        if not pc_df.empty:
            pc_df = pc_df.sort_values(["in_strict_hpa_surfaceome", "gene_symbol"], ascending=[False, True])
            pc_rows = [
                [
                    _md_escape(r.get("gene_symbol", "")),
                    "○" if bool(r.get("in_strict_hpa_surfaceome", False)) else "×",
                    _md_escape(r.get("antigen_modality_class", "")),
                    "✓" if bool(r.get("adc_primary_screen_pass", False)) else "－",
                    "✓" if bool(r.get("cart_primary_screen_pass", False)) else "－",
                    "✓" if bool(r.get("cart_tumor_intrinsic_screen_pass", False)) else "－",
                    _md_escape(r.get("tcga_compartment_class", "")),
                    _md_escape(r.get("target_os_compartment_class", "")),
                    _fmt_float(r.get("vital_max_tpm"), digits=2),
                    _md_escape(r.get("therapeutic_window_tier", "")),
                ]
                for _, r in pc_df.iterrows()
            ]
            lines.extend(
                [
                    "",
                    "##### 臨床陽性対照リカバリ一覧（23標的）",
                    "",
                    _markdown_table(
                        ["遺伝子", "HPA厳格膜", "モダリティ分類", "ADC一次通過", "CAR-T一次通過", "CAR-T腫瘍内在通過", "TCGA分類", "OS分類", "最大TPM", "標準ティア"],
                        pc_rows,
                    ),
                ]
            )

    lines.append("")
    return lines


def run_generate_report(
    config: PipelineConfig,
    base_dir: Path,
    *,
    target_audit: dict[str, dict[str, int]] | None = None,
    drug_audit: dict[str, dict[str, int]] | None = None,
) -> dict[str, Path]:
    """Generate plots, results/report.md, and results/run_metadata.json."""
    proc_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((proc_dir / "preprocess_summary.json").read_text(encoding="utf-8"))
    common_essentials = set(summary.get("common_essentials", []))
    if target_audit is None:
        ta_path = proc_dir / "target_audit.json"
        if ta_path.exists():
            target_audit = json.loads(ta_path.read_text(encoding="utf-8"))
    if drug_audit is None:
        da_path = proc_dir / "drug_audit.json"
        if da_path.exists():
            drug_audit = json.loads(da_path.read_text(encoding="utf-8"))
    secondary_audit: dict[str, Any] = {}
    sa_path = proc_dir / "secondary_audit.json"
    if sa_path.exists():
        secondary_audit = json.loads(sa_path.read_text(encoding="utf-8"))
    biomarker_audit: dict[str, Any] = {}
    ba_path = proc_dir / "biomarker_audit.json"
    if ba_path.exists():
        biomarker_audit = json.loads(ba_path.read_text(encoding="utf-8"))
    bm_expr_corr_path = results_dir / "biomarker_expression_drug_correlations.csv"
    bm_expr_corr_df = (
        pd.read_csv(bm_expr_corr_path)
        if (biomarker_audit.get("expression_biomarkers") and bm_expr_corr_path.exists())
        else pd.DataFrame()
    )
    bm_genetic_path = results_dir / "biomarker_genetic_drug_stratification.csv"
    bm_genetic_df = (
        pd.read_csv(bm_genetic_path, low_memory=False)
        if (biomarker_audit.get("genetic_biomarkers") and bm_genetic_path.exists())
        else pd.DataFrame()
    )
    pk_audit: dict[str, Any] = {}
    pk_audit_path = proc_dir / "pk_audit.json"
    if config.pk.reference_csv and pk_audit_path.exists():
        pk_audit = json.loads(pk_audit_path.read_text(encoding="utf-8"))
    confounder_audit: dict[str, Any] = {}
    ca_path = proc_dir / "confounder_audit.json"
    if config.statistics.confounders.enabled and ca_path.exists():
        confounder_audit = json.loads(ca_path.read_text(encoding="utf-8"))
    def _read_optional_csv(path: Path) -> pd.DataFrame:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(path, low_memory=False)

    fusion_audit: dict[str, Any] = {}
    fa_path = proc_dir / "fusion_audit.json"
    if config.statistics.fusions.enabled and fa_path.exists():
        fusion_audit = json.loads(fa_path.read_text(encoding="utf-8"))
    fusion_cat_df = _read_optional_csv(results_dir / "fusion_cell_line_catalog.csv") if fusion_audit else pd.DataFrame()
    fusion_rms_crispr_df = _read_optional_csv(results_dir / "fusion_rms_crispr_comparison.csv") if fusion_audit else pd.DataFrame()
    fusion_rms_prism_df = _read_optional_csv(results_dir / "fusion_rms_prism_comparison.csv") if fusion_audit else pd.DataFrame()
    pathway_audit: dict[str, Any] = {}
    pa_path = proc_dir / "pathway_audit.json"
    if config.statistics.pathways.enabled and pa_path.exists():
        pathway_audit = json.loads(pa_path.read_text(encoding="utf-8"))
    pw_enrich_df = _read_optional_csv(results_dir / "pathway_enrichment_crispr.csv") if pathway_audit else pd.DataFrame()
    pw_seleno_df = _read_optional_csv(results_dir / "pathway_selenocysteine_genes.csv") if pathway_audit else pd.DataFrame()
    pw_redox_drugs_df = _read_optional_csv(results_dir / "pathway_redox_drugs.csv") if pathway_audit else pd.DataFrame()
    pw_couplings_df = _read_optional_csv(results_dir / "pathway_seleno_drug_correlations.csv") if pathway_audit else pd.DataFrame()
    dossier_audit: dict[str, Any] = {}
    da_path = proc_dir / "dossier_audit.json"
    if config.dossiers.enabled and da_path.exists():
        dossier_audit = json.loads(da_path.read_text(encoding="utf-8"))
    sensitivity_audit: dict[str, Any] = {}
    sens_a_path = proc_dir / "sensitivity_audit.json"
    if sens_a_path.exists():
        sensitivity_audit = json.loads(sens_a_path.read_text(encoding="utf-8"))
    sens_overlap_df = _read_optional_csv(results_dir / "sensitivity_primary_secondary_overlap.csv")
    sens_slfn_df = _read_optional_csv(results_dir / "sensitivity_slfn11_stratified.csv")
    sens_gpx4_df = _read_optional_csv(results_dir / "sensitivity_gpx4_ewing_excluded.csv")
    sens_osteo_df = _read_optional_csv(results_dir / "sensitivity_osteosarcoma_qc_excluded.csv")
    external_val_audit: dict[str, Any] = {}
    ea_path = proc_dir / "external_val_audit.json"
    if config.statistics.external_validation.enabled and ea_path.exists():
        external_val_audit = json.loads(ea_path.read_text(encoding="utf-8"))
    ext_ctrp_df = _read_optional_csv(results_dir / "external_ctrp_gpx4_validation.csv") if external_val_audit else pd.DataFrame()
    ext_gdsc_df = _read_optional_csv(results_dir / "external_gdsc_drug_validation.csv") if external_val_audit else pd.DataFrame()
    ext_ov_df = _read_optional_csv(results_dir / "external_cell_line_overlap.csv") if external_val_audit else pd.DataFrame()
    patient_cohort_audit: dict[str, Any] = {}
    pca_path = proc_dir / "patient_cohort_audit.json"
    if config.statistics.patient_cohort.enabled and pca_path.exists():
        patient_cohort_audit = json.loads(pca_path.read_text(encoding="utf-8"))
    pc_pw_df = _read_optional_csv(results_dir / "patient_tcga_sarc_pathway_scores.csv") if patient_cohort_audit else pd.DataFrame()
    pc_sv_df = _read_optional_csv(results_dir / "patient_tcga_sarc_survival.csv") if patient_cohort_audit else pd.DataFrame()
    pc_tme_df = _read_optional_csv(results_dir / "patient_tcga_sarc_tme_correlations.csv") if patient_cohort_audit else pd.DataFrame()
    sl_resistance_audit: dict[str, Any] = {}
    sl_a_path = proc_dir / "sl_resistance_audit.json"
    if config.statistics.sl_resistance.enabled and sl_a_path.exists():
        sl_resistance_audit = json.loads(sl_a_path.read_text(encoding="utf-8"))
    sl_dep_df = _read_optional_csv(results_dir / "sl_genetic_dependencies.csv") if sl_resistance_audit else pd.DataFrame()
    res_crispr_df = _read_optional_csv(results_dir / "resistance_crispr_combinations.csv") if sl_resistance_audit else pd.DataFrame()
    res_expr_df = _read_optional_csv(results_dir / "resistance_expression_markers.csv") if sl_resistance_audit else pd.DataFrame()
    pediatric_cohort_audit: dict[str, Any] = {}
    ped_a_path = proc_dir / "pediatric_cohort_audit.json"
    if config.statistics.pediatric_cohort.enabled and ped_a_path.exists():
        pediatric_cohort_audit = json.loads(ped_a_path.read_text(encoding="utf-8"))
    ped_pw_df = _read_optional_csv(results_dir / "pediatric_target_os_pathway_summary.csv") if pediatric_cohort_audit else pd.DataFrame()
    ped_sv_df = _read_optional_csv(results_dir / "pediatric_target_os_survival.csv") if pediatric_cohort_audit else pd.DataFrame()
    ped_tme_df = _read_optional_csv(results_dir / "pediatric_target_os_tme_correlations.csv") if pediatric_cohort_audit else pd.DataFrame()
    therapeutic_window_audit: dict[str, Any] = {}
    tw_a_path = proc_dir / "therapeutic_window_audit.json"
    if config.statistics.therapeutic_window.enabled and tw_a_path.exists():
        therapeutic_window_audit = json.loads(tw_a_path.read_text(encoding="utf-8"))
    tw_dep_df = _read_optional_csv(results_dir / "therapeutic_window_dependencies.csv") if therapeutic_window_audit else pd.DataFrame()
    tw_surf_df = _read_optional_csv(results_dir / "surfaceome_adc_cart_targets.csv") if therapeutic_window_audit else pd.DataFrame()
    scrna_dissection_audit: dict[str, Any] = {}
    sc_a_path = proc_dir / "scrna_dissection_audit.json"
    if config.statistics.scrna_dissection.enabled and sc_a_path.exists():
        scrna_dissection_audit = json.loads(sc_a_path.read_text(encoding="utf-8"))
    sc_origin_df = _read_optional_csv(results_dir / "scrna_target_origin_audit.csv") if scrna_dissection_audit else pd.DataFrame()
    sc_tme_df = _read_optional_csv(results_dir / "scrna_tme_domain_shift.csv") if scrna_dissection_audit else pd.DataFrame()
    cohorts = summary["cohorts"]
    crispr_subtypes = cohorts["crispr"]["subtypes"]
    prism_subtypes = cohorts["prism"]["subtypes"]

    target_dfs: dict[str, pd.DataFrame] = {}
    for slug in crispr_subtypes:
        p = results_dir / f"target_genes_{slug}.csv"
        if p.exists():
            target_dfs[slug] = pd.read_csv(p, low_memory=False)

    drug_dfs: dict[str, pd.DataFrame] = {}
    approved_dfs: dict[str, pd.DataFrame] = {}
    sec_summary_dfs: dict[str, pd.DataFrame] = {}
    for slug in prism_subtypes:
        p_all = results_dir / f"drug_candidates_all_{slug}.csv"
        p_app = results_dir / f"drug_candidates_approved_{slug}.csv"
        p_sec = results_dir / f"drug_secondary_summary_{slug}.csv"
        if p_all.exists():
            drug_dfs[slug] = pd.read_csv(p_all, low_memory=False)
        if p_app.exists():
            approved_dfs[slug] = pd.read_csv(p_app, low_memory=False)
        if p_sec.exists():
            sec_summary_dfs[slug] = pd.read_csv(p_sec, low_memory=False)

    generated: dict[str, Path] = {}

    # 1. Volcano plots per subtype.
    for slug, df in target_dfs.items():
        label = crispr_subtypes[slug]["label"]
        out_p = results_dir / f"volcano_targets_{slug}.png"
        plot_target_volcano(
            df,
            out_p,
            subtype_label=label,
            fdr_threshold=config.statistics.fdr_threshold,
            effect_threshold=config.statistics.crispr.mean_diff_max,
        )
        generated[f"volcano_targets_{slug}"] = out_p

    for slug, df in drug_dfs.items():
        label = prism_subtypes[slug]["label"]
        out_p = results_dir / f"volcano_drugs_{slug}.png"
        plot_drug_volcano(
            df,
            out_p,
            subtype_label=label,
            fdr_threshold=config.statistics.fdr_threshold,
            effect_threshold=config.statistics.prism.mean_diff_max,
        )
        generated[f"volcano_drugs_{slug}"] = out_p

    # 2. Subtype heatmaps (targets & approved drugs).
    hm_targets = results_dir / "heatmap_targets.png"
    plot_subtype_heatmap(
        target_dfs,
        key_col="gene_symbol",
        label_col="gene_symbol",
        priority_mask_fn=lambda d: d["is_priority_target"].astype(bool) if "is_priority_target" in d.columns else pd.Series(False, index=d.index),
        top_n=config.report.heatmap_top_n,
        out_path=hm_targets,
        title=f"Top {config.report.heatmap_top_n} Sarcoma-Specific CRISPR Targets (Mean Diff)",
    )
    generated["heatmap_targets"] = hm_targets

    hm_drugs = results_dir / "heatmap_drugs.png"
    plot_subtype_heatmap(
        drug_dfs,
        key_col="compound_key",
        label_col="drug_name",
        priority_mask_fn=lambda d: d["tier"].isin(["Tier 1", "Tier 2a", "Tier 2b"]) if "tier" in d.columns else pd.Series(False, index=d.index),
        top_n=config.report.heatmap_top_n,
        out_path=hm_drugs,
        title=f"Top {config.report.heatmap_top_n} Approved Drug Candidates (Mean Diff)",
    )
    generated["heatmap_drugs"] = hm_drugs

    if biomarker_audit:
        bm_plot = results_dir / "biomarker_summary.png"
        plot_biomarker_summary(bm_expr_corr_df, bm_genetic_df, bm_plot)
        generated["biomarker_summary"] = bm_plot

    if pk_audit:
        pk_plot = results_dir / "pk_feasibility_scatter.png"
        plot_pk_feasibility(
            approved_dfs,
            sec_summary_dfs,
            pk_plot,
            reachable_ratio_min=config.pk.reachable_ratio_min,
            borderline_ratio_min=config.pk.borderline_ratio_min,
            max_dose_uM=config.statistics.secondary.max_dose_uM,
        )
        generated["pk_feasibility_scatter"] = pk_plot

    if fusion_audit:
        fus_plot = results_dir / "fusion_rms_stratification.png"
        plot_fusion_rms_stratification(
            fusion_cat_df,
            fusion_rms_crispr_df,
            fus_plot,
            spotlight_genes=config.statistics.fusions.rms_spotlight_genes,
        )
        generated["fusion_rms_stratification"] = fus_plot

    if pathway_audit:
        pw_plot = results_dir / "pathway_selenocysteine_heatmap.png"
        plot_pathway_selenocysteine(pw_enrich_df, pw_seleno_df, pw_plot)
        generated["pathway_selenocysteine_heatmap"] = pw_plot

    if external_val_audit and (results_dir / "external_validation_summary.png").exists():
        generated["external_validation_summary"] = results_dir / "external_validation_summary.png"

    if patient_cohort_audit and (results_dir / "patient_tcga_sarc_summary.png").exists():
        generated["patient_tcga_sarc_summary"] = results_dir / "patient_tcga_sarc_summary.png"

    if sl_resistance_audit and (results_dir / "sl_resistance_summary.png").exists():
        generated["sl_resistance_summary"] = results_dir / "sl_resistance_summary.png"

    if pediatric_cohort_audit and (results_dir / "pediatric_target_os_summary.png").exists():
        generated["pediatric_target_os_summary"] = results_dir / "pediatric_target_os_summary.png"

    if therapeutic_window_audit and (results_dir / "therapeutic_window_summary.png").exists():
        generated["therapeutic_window_summary"] = results_dir / "therapeutic_window_summary.png"

    if scrna_dissection_audit and (results_dir / "scrna_dissection_summary.png").exists():
        generated["scrna_dissection_summary"] = results_dir / "scrna_dissection_summary.png"

    # 3. Markdown report (7 sections).
    now_iso = datetime.now(timezone.utc).isoformat()
    primary_slug = "pan_sarcoma" if "pan_sarcoma" in drug_dfs else (next(iter(drug_dfs.keys()), "pan_sarcoma"))
    primary_drug_df = drug_dfs.get(primary_slug, pd.DataFrame())
    primary_app_df = approved_dfs.get(primary_slug, pd.DataFrame())
    primary_target_slug = "pan_sarcoma" if "pan_sarcoma" in target_dfs else (next(iter(target_dfs.keys()), "pan_sarcoma"))
    primary_target_df = target_dfs.get(primary_target_slug, pd.DataFrame())

    has_sec_active = bool(secondary_audit.get("subtypes"))
    has_bm_active = bool(biomarker_audit)
    has_pk_active = bool(pk_audit)
    has_conf_active = bool(confounder_audit)
    has_fus_active = bool(fusion_audit)
    has_pw_active = bool(pathway_audit)
    has_dossier_active = bool(dossier_audit.get("dossiers"))
    tags: list[str] = ["Phase 1"]
    if has_sec_active:
        tags.append("Secondary 用量反応検証")
    if has_bm_active:
        tags.append("発現/バイオマーカー")
    if has_pk_active:
        tags.append("PK到達性")
    if has_conf_active:
        tags.append("交絡補正")
    if has_fus_active:
        tags.append("融合遺伝子層別")
    if has_pw_active:
        tags.append("経路・セレノシステイン深掘り")
    if has_dossier_active:
        tags.append("臨床ドシエ")
    report_title = f"# 肉腫（Sarcoma）創薬標的・承認済み既存薬探索レポート（{' + '.join(tags)}）"
    report_lines: list[str] = [
        report_title,
        "",
        f"- 実行日時 (UTC): `{now_iso}`",
        f"- DepMap リリース: `{config.data.depmap_release}`",
        f"- PRISM リリース: `{config.data.prism_release}`",
        f"- 主要表示コホート: `{primary_slug}`（対照群: 非肉腫固形がん）",
        "",
        "## 1. エグゼクティブサマリー（承認済み既存薬 Top 20）",
        "",
    ]

    if not primary_app_df.empty:
        report_lines.append(_build_drug_table(primary_app_df.head(config.report.top_approved_n)))
    else:
        report_lines.append(
            f"有意基準（FDR < {config.statistics.fdr_threshold}, mean_diff <= {config.statistics.prism.mean_diff_max}）を満たす承認済み既存薬は **0 件** でした。"
        )
        if not primary_drug_df.empty and "is_exploratory_approved" in primary_drug_df.columns:
            expl = primary_drug_df[primary_drug_df["is_exploratory_approved"].astype(bool)].sort_values(
                by=["p_value", "mean_diff"], ascending=[True, True]
            )
            if not expl.empty:
                report_lines.extend(
                    [
                        "",
                        f"### 参考：探索的承認薬候補（FDR 未達・名目 p < {config.statistics.exploratory_p_threshold}）",
                        "",
                        "> ⚠ 以下の候補は多重検定補正（FDR）を満たしていません。仮説生成の参考情報として扱ってください。",
                        "",
                        _build_drug_table(expl.head(config.report.top_approved_n)),
                    ]
                )

    report_lines.extend(
        [
            "",
            "## 2. ポジティブコントロール妥当性確認",
            "",
            _build_positive_control_section(
                config, drug_dfs, target_dfs, common_essentials=common_essentials
            ),
            "",
            f"## 3. 肉腫特異的標的遺伝子 Top {config.report.top_targets_n}",
            "",
        ]
    )

    if not primary_target_df.empty:
        vuln_df = primary_target_df[pd.to_numeric(primary_target_df["mean_diff"], errors="coerce") < 0.0]
        if not vuln_df.empty:
            report_lines.append(_build_target_table(vuln_df.head(config.report.top_targets_n)))
        else:
            report_lines.append("肉腫脆弱性方向（`mean_diff < 0`）の標的遺伝子はありません。")
    else:
        report_lines.append("CRISPR 標的遺伝子データがありません。")

    report_lines.extend(
        [
            "",
            f"## 4. 臨床試験中（Phase 2/3）有望候補 Top {config.report.top_phase23_n}",
            "",
        ]
    )
    if not primary_drug_df.empty and "tier" in primary_drug_df.columns:
        tier3 = primary_drug_df[primary_drug_df["tier"] == "Tier 3"].head(config.report.top_phase23_n)
        if not tier3.empty:
            report_lines.append(_build_drug_table(tier3))
        else:
            report_lines.append("有意基準を満たす Tier 3（Phase 2/3）候補は 0 件です。")
    else:
        report_lines.append("PRISM 薬剤データがありません。")

    # Section 5: Subtype highlights, sample sizes, stats config, confounders.
    report_lines.extend(["", "## 5. サブタイプ別ハイライト・サンプル数・統計条件", ""])
    sample_rows: list[list[str]] = []
    all_slugs = sorted(set(crispr_subtypes.keys()) | set(prism_subtypes.keys()), key=lambda s: (0 if s == "pan_sarcoma" else 1, s))
    for slug in all_slugs:
        c_n = crispr_subtypes.get(slug, {}).get("n_sarcoma", "除外/なし")
        p_n = prism_subtypes.get(slug, {}).get("n_sarcoma", "除外/なし")
        n_pri_t = int(target_dfs[slug]["is_priority_target"].sum()) if slug in target_dfs and not target_dfs[slug].empty else 0
        n_app_d = len(approved_dfs[slug]) if slug in approved_dfs else 0
        sample_rows.append([slug, str(c_n), str(p_n), str(n_pri_t), str(n_app_d)])

    report_lines.append(
        _markdown_table(
            ["サブタイプ (slug)", "CRISPR n", "PRISM n", "優先標的数", "承認有意薬数"],
            sample_rows,
        )
    )
    prism_agg = summary.get("prism_aggregation", {})
    report_lines.extend(
        [
            "",
            f"- 対照群（非肉腫固形がん）株数: CRISPR `n = {cohorts['crispr']['n_control']}`, PRISM `n = {cohorts['prism']['n_control']}`",
            f"- 非がん株・指定除外件数: `{cohorts['excluded_non_cancer_or_type']}`",
            f"- 同一 `PatientID` 重複株数（肉腫群）: CRISPR `{cohorts['crispr']['patient_duplicates_sarcoma']}`, PRISM `{cohorts['prism']['patient_duplicates_sarcoma']}`（重複除去設定: `{cohorts['deduplicate_by_patient']}`）",
            f"- 共通必須遺伝子数（FDR 計算前除外リスト）: `{summary.get('common_essentials_count', 0)}`",
            f"- PRISM 化合物重複集約: `{prism_agg.get('n_prism_features_before', 0)}` → `{prism_agg.get('n_prism_compounds_after', 0)}`（集約 `{prism_agg.get('n_prism_duplicates_collapsed', 0)}` 件）",
            f"- 主検定: Welch の t 検定 + Benjamini-Hochberg FDR（`fdr < {config.statistics.fdr_threshold}`）、補助検定: Mann-Whitney U 検定",
            f"- 効果量符号規約: `mean_diff = mean(Sarcoma) - mean(Control)`（負が肉腫特異的高致死性／高感受性）、Cohen's d は Welch 型",
            f"- CRISPR 優先標的閾値: `sarcoma_mean < {config.statistics.crispr.sarcoma_mean_max}`, `control_mean >= {config.statistics.crispr.control_mean_min}`, `mean_diff <= {config.statistics.crispr.mean_diff_max}`, `median_diff < 0`, `n_dependent >= {config.statistics.crispr.min_dependent_lines}`",
            f"- PRISM 閾値: `mean_diff <= {config.statistics.prism.mean_diff_max}`, `control_median >= {config.statistics.prism.control_median_min}`（未満は汎毒性 `is_pan_toxic = True`）",
            "",
            "> **交絡因子の注記**: 培養形態（`GrowthPattern`）、発現ベース増殖スコア、患者年齢層（`AgeCategory`）、性別（`Sex`）による HC3 ロバスト OLS 感度分析結果を下表「交絡因子調整・感度分析サマリー」に掲載しています。"
            if has_conf_active
            else "> **交絡因子の注記**: 細胞増殖速度（倍加時間）、培養形態（`GrowthPattern`: 接着/懸濁）、患者年齢層（小児・AYA系 vs 成人）は Phase 1 では統計的に調整されていません。",
        ]
    )

    # Subtype-specific highlight subsections (approved drugs Top 10 & priority targets Top 10).
    sub_idx = 1
    for slug in all_slugs:
        if slug == "pan_sarcoma":
            continue
        sub_app = approved_dfs.get(slug, pd.DataFrame())
        sub_tgt = target_dfs.get(slug, pd.DataFrame())
        sub_pri_tgt = (
            sub_tgt[sub_tgt["is_priority_target"].astype(bool)]
            if (not sub_tgt.empty and "is_priority_target" in sub_tgt.columns)
            else pd.DataFrame()
        )
        if sub_app.empty and sub_pri_tgt.empty:
            continue
        label = (
            crispr_subtypes.get(slug, {}).get("label")
            or prism_subtypes.get(slug, {}).get("label")
            or slug
        )
        report_lines.extend(["", f"### 5.{sub_idx} {label} (`{slug}`)", ""])
        if not sub_app.empty:
            report_lines.extend(
                [
                    "#### 承認済み既存薬 Top 10",
                    "",
                    _build_drug_table(sub_app.head(10)),
                    "",
                ]
            )
        if not sub_pri_tgt.empty:
            report_lines.extend(
                [
                    "#### 優先標的遺伝子 Top 10",
                    "",
                    _build_target_table(sub_pri_tgt.head(10)),
                    "",
                ]
            )
        sub_idx += 1

    input_hashes = dict(summary.get("input_hashes", {}))
    if secondary_audit.get("sha256"):
        input_hashes["prism_secondary"] = str(secondary_audit["sha256"])
    for omics_key, omics_info in biomarker_audit.get("input_files", {}).items():
        if isinstance(omics_info, dict) and omics_info.get("sha256"):
            input_hashes[omics_key] = str(omics_info["sha256"])
    for ext_key, ext_info in external_val_audit.get("sources", {}).items():
        if isinstance(ext_info, dict) and ext_info.get("sha256"):
            input_hashes[ext_key] = str(ext_info["sha256"])
    if patient_cohort_audit.get("sha256"):
        input_hashes["tcga_sarc_tarball"] = str(patient_cohort_audit["sha256"])
    if pediatric_cohort_audit.get("sha256"):
        input_hashes["target_os_tarball"] = str(pediatric_cohort_audit["sha256"])
    for tw_key, tw_info in therapeutic_window_audit.get("inputs", {}).items():
        if isinstance(tw_info, dict) and tw_info.get("sha256"):
            input_hashes[tw_key] = str(tw_info["sha256"])
    for sc_key, sc_info in scrna_dissection_audit.get("inputs", {}).items():
        if isinstance(sc_info, dict) and sc_info.get("sha256"):
            input_hashes[f"scrna_{sc_key}"] = str(sc_info["sha256"])
    if pk_audit.get("sha256"):
        input_hashes["pk_reference_csv"] = str(pk_audit["sha256"])
    if fusion_audit.get("sha256"):
        input_hashes["omics_fusion"] = str(fusion_audit["sha256"])
    pmda_ref_info: dict[str, Any] = {"present": False}
    if config.approval.reference_csv:
        ref_path = base_dir / config.approval.reference_csv
        if ref_path.exists():
            ref_sha = compute_sha256(ref_path)
            input_hashes["pmda_reference_csv"] = ref_sha
            pmda_ref_info = {
                "present": True,
                "path": config.approval.reference_csv,
                "sha256": ref_sha,
            }
            ref_meta_path = ref_path.parent / "pmda_reference_metadata.json"
            if ref_meta_path.exists():
                pmda_ref_info["metadata"] = json.loads(
                    ref_meta_path.read_text(encoding="utf-8")
                )

    if pmda_ref_info["present"]:
        rm = pmda_ref_info.get("metadata", {})
        pmda_section_lines = [
            f"- **PMDA 参照テーブル**: `{pmda_ref_info['path']}`（SHA-256: `{pmda_ref_info['sha256'][:16]}...`）",
        ]
        if rm:
            pmda_section_lines.append(
                f"  - 出典: {rm.get('source', 'local CSV')} / 生成日: `{rm.get('generated_at', 'unknown')}` / "
                f"件数: {rm.get('output_rows', '?')} 件（うち PMDA 承認 {rm.get('pmda_approved_count', '?')} 件）"
            )
        pmda_section_lines.append(
            "  - 注: 国内の最新承認状況・保険適用条件は、臨床研究計画時に PMDA 添付文書で最終確認が必要です。"
        )
    else:
        pmda_section_lines = ["- **PMDA 参照テーブル**: 未配置（`PMDA = 未照合`）"]

    sec_section_lines: list[str] = []
    if secondary_audit.get("subtypes"):
        min_s_sec = secondary_audit.get("min_samples_sarcoma", config.statistics.secondary.min_samples_sarcoma)
        sec_rows: list[list[str]] = []
        for s_slug, s_meta in secondary_audit["subtypes"].items():
            n_val = s_meta.get("sec_n_sarcoma", 0)
            n_display = f"{n_val} (<{min_s_sec} 除外)" if s_meta.get("sec_below_min_samples") else str(n_val)
            sec_rows.append(
                [
                    s_slug,
                    n_display,
                    str(s_meta.get("sec_compounds_tested", 0)),
                    str(s_meta.get("sec_fdr_validated_total", 0)),
                    f"{s_meta.get('primary_approved_covered', 0)} / {s_meta.get('primary_approved_total', 0)}",
                    str(s_meta.get("primary_approved_validated", 0)),
                    str(s_meta.get("primary_approved_sub_uM", 0)),
                ]
            )
        sec_section_lines = [
            "",
            "### PRISM Secondary Screen（8点用量反応曲線 AUC / IC50）検証サマリー",
            "",
            (
                f"- 優先スクリーン: `{secondary_audit.get('prefer_screen_id', 'MTS010')}` / "
                f"IC50 打ち切り範囲: `[{secondary_audit.get('min_dose_uM', 0.00061)}, {secondary_audit.get('max_dose_uM', 10.0)}] µM` / "
                f"AUC クリップ上限: `{secondary_audit.get('max_auc_clip', 1.5)}` / "
                f"Secondary名目基準: `AUC差 <= {secondary_audit.get('min_auc_diff_max', -0.1)}`, `p < {config.statistics.exploratory_p_threshold}`, `R² >= {secondary_audit.get('min_median_r2', 0.3)}`, `IC50 < {secondary_audit.get('max_dose_uM', 10.0)} µM`"
            ),
            "",
            _markdown_table(
                ["サブタイプ", "Secondary n", "評価薬剤数", "全薬FDR検証", "Primary承認薬カバー", "用量反応確認 ✓", "IC50 < 1 µM"],
                sec_rows,
            ),
        ]
        # Detailed validation table for covered Primary approved hits.
        detail_rows: list[list[str]] = []
        for s_slug in sorted(approved_dfs.keys(), key=lambda x: (0 if x == "pan_sarcoma" else 1, x)):
            a_df = approved_dfs[s_slug]
            if a_df.empty or "sec_ic50_sarcoma_median_uM" not in a_df.columns:
                continue
            for _, r in a_df.iterrows():
                if pd.isna(r.get("sec_n_sarcoma")):
                    continue
                fold_v = r.get("sec_ic50_fold_selectivity")
                fold_str = f"{float(fold_v):.1f}x" if pd.notna(fold_v) and np.isfinite(float(fold_v)) else "－"
                val_str = "✓" if (pd.notna(r.get("sec_validated")) and bool(r.get("sec_validated"))) else "－"
                detail_rows.append(
                    [
                        s_slug,
                        _md_escape(r.get("drug_name", "")),
                        str(int(r["sec_n_sarcoma"])),
                        _md_escape(r.get("sec_screens_used", "")),
                        _fmt_float(r.get("sec_auc_diff")),
                        _fmt_float(r.get("sec_auc_mwu_p")),
                        _fmt_ic50(r.get("sec_ic50_sarcoma_median_uM")),
                        _fmt_ic50(r.get("sec_ic50_control_median_uM")),
                        fold_str,
                        _fmt_float(r.get("sec_sarcoma_median_r2"), digits=2),
                        _md_escape(r.get("sec_potency_tier", "")),
                        val_str,
                    ]
                )
        if detail_rows:
            sec_section_lines.extend(
                [
                    "",
                    "#### Primary 承認済み候補の Secondary 用量反応詳細",
                    "",
                    _markdown_table(
                        ["サブタイプ", "薬剤名", "Sec n", "スクリーン", "Sec AUC差", "MWU p", "Sec IC50", "対照IC50", "選択性", "Sec R²", "力価区分", "検証"],
                        detail_rows,
                    ),
                ]
            )
        sec_section_lines.extend(
            [
                "",
                "> **バッチ混在の注記**: `MTS010`（再測定）が存在する細胞株は `MTS010` を優先し、存在しない細胞株は `HTS002`/`MTS006` を使用するため、同一薬剤内で複数スクリーンが混在する場合があります。",
                "",
            ]
        )

    sec_citation_line = (
        f"- **PRISM Secondary Screen**: PRISM Repurposing 19Q4 Secondary (`{secondary_audit['filename']}`, "
        f"優先 `{secondary_audit.get('prefer_screen_id', 'MTS010')}`)"
        if secondary_audit.get("filename")
        else "- **PRISM Secondary Screen**: 未統合"
    )

    bm_section_lines = _build_biomarker_report_section(
        biomarker_audit, bm_expr_corr_df, bm_genetic_df, config
    )
    pk_section_lines = _build_pk_report_section(
        pk_audit, approved_dfs, sec_summary_dfs, bm_expr_corr_df, bm_genetic_df
    )
    conf_section_lines = _build_confounder_report_section(
        confounder_audit, target_dfs, approved_dfs, config
    )
    fusion_section_lines = _build_fusion_report_section(
        fusion_audit, fusion_cat_df, fusion_rms_crispr_df, fusion_rms_prism_df, config
    )
    pathway_section_lines = _build_pathway_report_section(
        pathway_audit, pw_enrich_df, pw_seleno_df, pw_redox_drugs_df, pw_couplings_df, config
    )
    dossier_section_lines = _build_dossier_report_section(dossier_audit)
    sensitivity_section_lines = _build_sensitivity_report_section(
        sens_overlap_df, sens_slfn_df, sens_gpx4_df, sens_osteo_df
    )
    external_val_section_lines = _build_external_validation_report_section(
        external_val_audit, ext_ctrp_df, ext_gdsc_df, ext_ov_df
    )
    patient_cohort_section_lines = _build_patient_cohort_report_section(
        patient_cohort_audit, pc_pw_df, pc_sv_df, pc_tme_df
    )
    sl_resistance_section_lines = _build_sl_resistance_report_section(
        sl_resistance_audit,
        sl_dep_df,
        res_crispr_df,
        res_expr_df,
        fdr_threshold=config.statistics.fdr_threshold,
    )
    pediatric_cohort_section_lines = _build_pediatric_cohort_report_section(
        pediatric_cohort_audit, ped_pw_df, ped_sv_df, ped_tme_df
    )
    therapeutic_window_section_lines = _build_therapeutic_window_report_section(
        therapeutic_window_audit, tw_dep_df, tw_surf_df
    )
    scrna_dissection_section_lines = _build_scrna_dissection_report_section(
        scrna_dissection_audit, sc_origin_df, sc_tme_df
    )
    fusion_citation_line = (
        f"- **DepMap 融合遺伝子**: `{fusion_audit['filename']}` (SHA-256: `{str(fusion_audit.get('sha256', ''))[:16]}...`)"
        if fusion_audit.get("filename")
        else "- **DepMap 融合遺伝子**: 未統合"
    )
    bm_files = biomarker_audit.get("input_files", {})
    bm_citation_line = (
        "- **DepMap 発現・変異・コピー数**: "
        + ", ".join(f"`{v['filename']}`" for v in bm_files.values() if isinstance(v, dict) and v.get("filename"))
        if bm_files
        else "- **DepMap 発現・変異・コピー数**: 未統合"
    )
    pk_citation_line = (
        f"- **臨床 PK 参照テーブル（unbound Cmax）**: `{pk_audit['reference_csv']}` "
        f"(SHA-256: `{str(pk_audit.get('sha256', ''))[:16]}...`, Liston & Davis *Clin Cancer Res* 2017 `PMC5511563` + FDA 添付文書補完)"
        if pk_audit.get("reference_csv")
        else "- **臨床 PK 参照テーブル（unbound Cmax）**: 未統合"
    )
    pk_limitation_line = (
        "- **PK 動態（AUC / t1/2 / 腫瘍内集積）の未評価**: `unbound Cmax / IC50` 照合はピーク濃度ベースであり、定常状態曝露時間・代謝物寄与・組織移行性は別途評価が必要です。"
        if has_pk_active
        else "- **臨床到達濃度（unbound Cmax）の未自動照合**: ウェット検証前に Secondary screen の IC50/AUC と臨床遊離血中濃度（unbound Cmax）の比較確認が必須。"
    )
    limitations_next = (
        "- **今後の拡張推奨事項**: 直接GPX4阻害薬（RSL3/ML210等）を含むウェット検証、併用療法・曝露動態（AUC/t1/2）の検討、および患者由来オルガノイド/PDXでの検証。"
        if has_dossier_active
        else (
            "- **今後の拡張推奨事項**: 上位候補の臨床1ページ薬剤ドシエ作成、直接GPX4阻害薬（RSL3/ML210等）を含むウェット検証、および患者由来オルガノイド/PDXでの検証。"
            if (has_fus_active or has_pw_active)
            else (
                "- **今後の拡張推奨事項**: 融合遺伝子統合（FP-RMS vs FN-RMS 分離）、セレノシステイン経路の深掘り、および患者由来オルガノイドでの検証。"
                if has_conf_active
                else (
                    "- **今後の拡張推奨事項**: 増殖速度・培養形態・年齢層の統計的調整、融合遺伝子統合（FP-RMS vs FN-RMS 分離）、および患者由来オルガノイドでの検証。"
                    if (has_bm_active or has_pk_active)
                    else "- **Phase 2 推奨事項**: DepMap 発現量データ（`OmicsExpressionProteinCodingGenesTPMLogp1.csv`）による非発現遺伝子除外、Cmax 自動照合、および増殖速度補正。"
                )
            )
        )
    )

    report_lines.extend(
        [
            *sec_section_lines,
            *bm_section_lines,
            *pk_section_lines,
            *conf_section_lines,
            *fusion_section_lines,
            *pathway_section_lines,
            *dossier_section_lines,
            *sensitivity_section_lines,
            *external_val_section_lines,
            *patient_cohort_section_lines,
            *sl_resistance_section_lines,
            *pediatric_cohort_section_lines,
            *therapeutic_window_section_lines,
            *scrna_dissection_section_lines,
            "",
            "## 6. 解析の限界（Limitations）と Phase 2 推奨事項",
            "",
            "- **正常臓器毒性の未評価**: 対照群は非肉腫固形がん細胞株であり、心筋・骨髄・肝・腎・神経などの正常組織毒性は別途評価が必要です。",
            "- **2D 単剤培養による偽陰性**: 肝 CYP 代謝が必要なプロドラッグ（イホスファミド、シクロホスファミド、ダカルバジン等）は PRISM 2D 培養では検出されにくい。",
            "- **腫瘍微小環境・免疫応答・併用療法の非対象**: 免疫チェックポイント阻害薬、血管新生阻害薬の微小環境依存作用、併用療法はスコープ外。",
            pk_limitation_line,
            limitations_next,
            "",
            "## 7. データソース・ライセンス・引用情報",
            "",
            f"- **DepMap**: {config.data.depmap_release}（Tsherniak et al., *Cell* 2017; Meyers et al., *Nature Genetics* 2017; Dempster et al., *Genome Biology* 2021）",
            f"- **PRISM Repurposing**: {config.data.prism_release}（Corsello et al., *Nature Cancer* 2020）",
            sec_citation_line,
            bm_citation_line,
            fusion_citation_line,
            pk_citation_line,
            (
                f"- **TARGET GDC Osteosarcoma (`os_target_gdc`)**: cBioPortal REST API "
                f"(SHA-256: `{str(pediatric_cohort_audit.get('sha256', ''))[:16]}...`, 小児/AYA 骨肉腫 RNA-seq TPM)"
                if pediatric_cohort_audit.get("source_present")
                else "- **TARGET GDC Osteosarcoma (`os_target_gdc`)**: 未統合"
            ),
            (
                "- **GTEx v10（正常組織参照 RNA-seq TPM）**: "
                f"`{therapeutic_window_audit.get('inputs', {}).get('gtex_v10_median_tpm', {}).get('filename', '')}` "
                f"(SHA-256: `{str(therapeutic_window_audit.get('inputs', {}).get('gtex_v10_median_tpm', {}).get('sha256', ''))[:16]}...`, "
                "GTEx Consortium, *Science* 2020; Release v10 RNASeQCv2.4.2)"
                if therapeutic_window_audit.get("inputs", {}).get("gtex_v10_median_tpm", {}).get("sha256")
                else "- **GTEx v10（正常組織参照 RNA-seq TPM）**: 未統合"
            ),
            (
                "- **Human Protein Atlas (HPA)**: "
                f"`proteinatlas.tsv.zip` / `normal_ihc_data.tsv.zip` / `subcellular_location.tsv.zip` "
                f"(SHA-256 prefix: `{str(therapeutic_window_audit.get('inputs', {}).get('hpa_proteinatlas', {}).get('sha256', ''))[:12]}` / "
                f"`{str(therapeutic_window_audit.get('inputs', {}).get('hpa_normal_ihc', {}).get('sha256', ''))[:12]}` / "
                f"`{str(therapeutic_window_audit.get('inputs', {}).get('hpa_subcellular_location', {}).get('sha256', ''))[:12]}`; "
                "Uhlén et al., *Science* 2015; CC BY-SA 3.0 / 4.0)"
                if therapeutic_window_audit.get("inputs", {}).get("hpa_proteinatlas", {}).get("sha256")
                else "- **Human Protein Atlas (HPA)**: 未統合"
            ),
            (
                "- **表面プロテオーム患者バンドル (cBioPortal)**: "
                f"`{therapeutic_window_audit.get('inputs', {}).get('tcga_sarc_surfaceome_tarball', {}).get('filename', '')}` "
                f"(SHA-256: `{str(therapeutic_window_audit.get('inputs', {}).get('tcga_sarc_surfaceome_tarball', {}).get('sha256', ''))[:12]}...`), "
                f"`{therapeutic_window_audit.get('inputs', {}).get('target_os_surfaceome_tarball', {}).get('filename', '')}` "
                f"(SHA-256: `{str(therapeutic_window_audit.get('inputs', {}).get('target_os_surfaceome_tarball', {}).get('sha256', ''))[:12]}...`)"
                if therapeutic_window_audit.get("inputs", {}).get("tcga_sarc_surfaceome_tarball", {}).get("sha256")
                else "- **表面プロテオーム患者バンドル (cBioPortal)**: 未統合"
            ),
            (
                "- **公開 scRNA-seq コホート**: `GSE131309` 滑膜肉腫（Jerby-Arnon et al., *Nature Medicine* 2021; `author_annotated`）、"
                "`GSE152048` 骨肉腫（Zhou et al., *Nature Communications* 2020; `marker_inferred`）"
                if scrna_dissection_audit.get("source_present")
                else "- **公開 scRNA-seq コホート**: 未統合"
            ),
            f"- **ChEMBL API**: 有効=`{config.approval.enable_chembl_api}`（照合実行日: `{now_iso}`）",
            f"- **KEGG DRUG API（実行時照合）**: 有効=`{config.approval.enable_kegg_api}`（学術利用・非商用限定ライセンス）",
            *pmda_section_lines,
            "",
        ]
    )

    report_path = results_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    generated["report"] = report_path

    # 4. Provenance metadata JSON.
    run_metadata: dict[str, Any] = {
        "generated_at": now_iso,
        "config_snapshot": config.model_dump(mode="json"),
        "input_hashes": input_hashes,
        "pmda_reference": pmda_ref_info,
        "secondary_audit": secondary_audit,
        "biomarker_audit": biomarker_audit,
        "pk_audit": pk_audit,
        "confounder_audit": confounder_audit,
        "fusion_audit": fusion_audit,
        "pathway_audit": pathway_audit,
        "dossier_audit": dossier_audit,
        "sensitivity_audit": sensitivity_audit,
        "external_val_audit": external_val_audit,
        "patient_cohort_audit": patient_cohort_audit,
        "sl_resistance_audit": sl_resistance_audit,
        "pediatric_cohort_audit": pediatric_cohort_audit,
        "therapeutic_window_audit": therapeutic_window_audit,
        "scrna_dissection_audit": scrna_dissection_audit,
        "exclusion_summary": {
            "excluded_non_cancer_or_type": cohorts.get("excluded_non_cancer_or_type", 0),
            "common_essentials_count": summary.get("common_essentials_count", 0),
            "prism_aggregation": prism_agg,
            "target_audit": target_audit or {},
            "drug_audit": drug_audit or {},
        },
        "versions": _package_versions(),
        "generated_files": {k: str(v.name) for k, v in generated.items()},
    }
    metadata_path = results_dir / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    generated["run_metadata"] = metadata_path
    logger.info("Report complete: %s, metadata: %s", report_path, metadata_path)
    return generated
