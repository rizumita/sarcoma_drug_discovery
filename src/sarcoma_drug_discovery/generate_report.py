"""Step 5: Visualization, clinical-ready Markdown report, and provenance metadata."""

from __future__ import annotations

import json
import logging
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


def _build_drug_table(df: pd.DataFrame) -> str:
    has_sec = "sec_ic50_sarcoma_median_uM" in df.columns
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
    rows: list[list[str]] = []
    for _, r in df.iterrows():
        ind = r.get("approved_indications") or r.get("indication") or ""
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
        rows.append(row_cells)
    return _markdown_table(headers, rows)


def _build_target_table(df: pd.DataFrame) -> str:
    has_expr = "expr_sarcoma_median_log2tpm" in df.columns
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
        rows.append(cells)
    return _markdown_table(headers, rows)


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
        pd.read_csv(bm_genetic_path)
        if (biomarker_audit.get("genetic_biomarkers") and bm_genetic_path.exists())
        else pd.DataFrame()
    )
    cohorts = summary["cohorts"]
    crispr_subtypes = cohorts["crispr"]["subtypes"]
    prism_subtypes = cohorts["prism"]["subtypes"]

    target_dfs: dict[str, pd.DataFrame] = {}
    for slug in crispr_subtypes:
        p = results_dir / f"target_genes_{slug}.csv"
        if p.exists():
            target_dfs[slug] = pd.read_csv(p)

    drug_dfs: dict[str, pd.DataFrame] = {}
    approved_dfs: dict[str, pd.DataFrame] = {}
    for slug in prism_subtypes:
        p_all = results_dir / f"drug_candidates_all_{slug}.csv"
        p_app = results_dir / f"drug_candidates_approved_{slug}.csv"
        if p_all.exists():
            drug_dfs[slug] = pd.read_csv(p_all)
        if p_app.exists():
            approved_dfs[slug] = pd.read_csv(p_app)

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

    # 3. Markdown report (7 sections).
    now_iso = datetime.now(timezone.utc).isoformat()
    primary_slug = "pan_sarcoma" if "pan_sarcoma" in drug_dfs else (next(iter(drug_dfs.keys()), "pan_sarcoma"))
    primary_drug_df = drug_dfs.get(primary_slug, pd.DataFrame())
    primary_app_df = approved_dfs.get(primary_slug, pd.DataFrame())
    primary_target_slug = "pan_sarcoma" if "pan_sarcoma" in target_dfs else (next(iter(target_dfs.keys()), "pan_sarcoma"))
    primary_target_df = target_dfs.get(primary_target_slug, pd.DataFrame())

    has_sec_active = bool(secondary_audit.get("subtypes"))
    has_bm_active = bool(biomarker_audit)
    if has_sec_active and has_bm_active:
        report_title = "# 肉腫（Sarcoma）創薬標的・承認済み既存薬探索レポート（Phase 1 + Secondary + 発現/バイオマーカー統合）"
    elif has_sec_active:
        report_title = "# 肉腫（Sarcoma）創薬標的・承認済み既存薬探索レポート（Phase 1 + Secondary 用量反応検証）"
    elif has_bm_active:
        report_title = "# 肉腫（Sarcoma）創薬標的・承認済み既存薬探索レポート（Phase 1 + 発現/バイオマーカー統合）"
    else:
        report_title = "# 肉腫（Sarcoma）創薬標的・承認済み既存薬探索レポート（Phase 1）"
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
            "> **交絡因子の注記**: 細胞増殖速度（倍加時間）、培養形態（`GrowthPattern`: 接着/懸濁）、患者年齢層（小児・AYA系 vs 成人）は Phase 1 では統計的に調整されていません。",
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
                f"直交検証基準: `AUC差 <= {secondary_audit.get('min_auc_diff_max', -0.1)}`, `p < {config.statistics.exploratory_p_threshold}`, `R² >= {secondary_audit.get('min_median_r2', 0.3)}`, `IC50 < {secondary_audit.get('max_dose_uM', 10.0)} µM`"
            ),
            "",
            _markdown_table(
                ["サブタイプ", "Secondary n", "評価薬剤数", "全薬FDR検証", "Primary承認薬カバー", "直交検証 ✓", "IC50 < 1 µM"],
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
    bm_files = biomarker_audit.get("input_files", {})
    bm_citation_line = (
        "- **DepMap 発現・変異・コピー数**: "
        + ", ".join(f"`{v['filename']}`" for v in bm_files.values() if isinstance(v, dict) and v.get("filename"))
        if bm_files
        else "- **DepMap 発現・変異・コピー数**: 未統合"
    )
    limitations_next = (
        "- **今後の拡張推奨事項**: 臨床到達濃度（unbound Cmax）の自動照合、増殖速度・培養形態の統計的調整、および単一細胞／患者由来オルガノイドでの検証。"
        if has_bm_active
        else "- **Phase 2 推奨事項**: DepMap 発現量データ（`OmicsExpressionProteinCodingGenesTPMLogp1.csv`）による非発現遺伝子除外、Cmax 自動照合、および増殖速度補正。"
    )

    report_lines.extend(
        [
            *sec_section_lines,
            *bm_section_lines,
            "",
            "## 6. 解析の限界（Limitations）と Phase 2 推奨事項",
            "",
            "- **正常臓器毒性の未評価**: 対照群は非肉腫固形がん細胞株であり、心筋・骨髄・肝・腎・神経などの正常組織毒性は別途評価が必要です。",
            "- **2D 単剤培養による偽陰性**: 肝 CYP 代謝が必要なプロドラッグ（イホスファミド、シクロホスファミド、ダカルバジン等）は PRISM 2D 培養では検出されにくい。",
            "- **腫瘍微小環境・免疫応答・併用療法の非対象**: 免疫チェックポイント阻害薬、血管新生阻害薬の微小環境依存作用、併用療法はスコープ外。",
            "- **臨床到達濃度（unbound Cmax）の未自動照合**: ウェット検証前に Secondary screen の IC50/AUC と臨床遊離血中濃度（unbound Cmax）の比較確認が必須。",
            limitations_next,
            "",
            "## 7. データソース・ライセンス・引用情報",
            "",
            f"- **DepMap**: {config.data.depmap_release}（Tsherniak et al., *Cell* 2017; Meyers et al., *Nature Genetics* 2017; Dempster et al., *Genome Biology* 2021）",
            f"- **PRISM Repurposing**: {config.data.prism_release}（Corsello et al., *Nature Cancer* 2020）",
            sec_citation_line,
            bm_citation_line,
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
