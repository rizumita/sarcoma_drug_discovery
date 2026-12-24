"""Step 4h: Curated sarcoma CRISPR pathway enrichment & selenocysteine/GPX4/redox deep-dive."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sarcoma_drug_discovery.analyze_biomarkers import load_omics_gene_matrix
from sarcoma_drug_discovery.analyze_confounders import (
    _build_design_covariates,
    build_model_covariates,
    compute_proliferation_score,
    fit_ols_hc3_batch,
)
from sarcoma_drug_discovery.analyze_targets import compute_group_statistics
from sarcoma_drug_discovery.config import PipelineConfig
from sarcoma_drug_discovery.preprocess import normalize_drug_name, parse_gene_column

logger = logging.getLogger(__name__)

CURATED_PATHWAYS: dict[str, list[str]] = {
    "Selenocysteine Biosynthesis & Translation": [
        "PSTK", "SEPSECS", "SEPHS2", "EEFSEC", "SECISBP2", "SCLY", "TRIT1",
    ],
    "Selenoproteins & Thioredoxin Redox": [
        "GPX4", "TXNRD1", "TXNRD2", "TXN", "TXNDC17", "GPX1", "GPX8",
        "SELENOF", "SELENOH", "SELENOK", "SELENOM", "SELENOO", "SELENOS",
        "SELENOT", "SELENOW", "PRDX1", "PRDX2", "PRDX3",
    ],
    "Iron-Sulfur (Fe-S) Cluster Biogenesis": [
        "FXN", "GLRX3", "NFS1", "ISCU", "LYRM4", "FDX1", "FDX2",
        "CIAO1", "CIAO2B", "CIAO3", "MMS19", "NUBP1", "NUBP2",
        "ABCB7", "BOLA2", "BOLA3", "NFU1", "GLRX5",
    ],
    "Glutathione & Ferroptosis Defense": [
        "GPX4", "SLC7A11", "GCLC", "GCLM", "GSS", "GSR", "AIFM2",
        "DHODH", "GCH1", "NFE2L2", "KEAP1", "ACSL4", "LPCAT3",
        "TFRC", "FTH1", "FTL",
    ],
    "Mevalonate / IPP / CoQ10 Axis": [
        "HMGCR", "HMGCS1", "MVK", "PMVK", "MVD", "IDI1", "FDPS",
        "GGPS1", "FDFT1", "SQLE", "COQ2", "PDSS1", "PDSS2",
    ],
    "Mesenchymal / EMT & Sarcoma TFs": [
        "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "TWIST2", "SOX9",
        "SOX10", "PAX3", "FOXO1", "MYOD1", "MYOG", "FLI1", "EWSR1",
        "PRRX1", "WWTR1", "YAP1",
    ],
    "DNA Damage Response & PARP/HR": [
        "BRCA1", "BRCA2", "PALB2", "RAD51", "ATR", "CHEK1", "WEE1",
        "PARP1", "TDP1", "TDP2", "LIG1", "SLFN11", "ATM", "PRKDC",
        "FANCA", "FANCD2", "XRCC1",
    ],
    "Cell Cycle & p53/RB1/CDK4-6": [
        "MDM2", "MDM4", "TP53", "CDK4", "CDK6", "CCND1", "CCND2",
        "CCND3", "RB1", "CDKN2A", "CDK2", "CCNE1", "AURKA", "AURKB",
        "PLK1", "WEE1",
    ],
    "Chromatin Remodeling & Epigenetics": [
        "SMARCB1", "SMARCA4", "ARID1A", "SS18", "EZH2", "EED", "SUZ12",
        "KDM1A", "BRD2", "BRD3", "BRD4", "HDAC1", "HDAC2", "HDAC3",
        "EP300", "CREBBP", "KMT2A", "MEN1", "STAG1", "STAG2",
    ],
    "RTK / IGF1R / FGFR / PI3K-mTOR": [
        "IGF1R", "IRS1", "IRS2", "FGFR1", "FGFR4", "PDGFRA", "KIT",
        "ALK", "MET", "EGFR", "PIK3CA", "AKT1", "MTOR", "RPTOR", "RICTOR",
    ],
    "ER Membrane Protein Complex (EMC)": [
        "EMC1", "EMC2", "EMC3", "EMC4", "EMC6", "EMC7", "EMC8",
        "EMC10", "MMGT1", "SEC61A1", "CNPY2", "HSPA5",
    ],
    "Nucleotide & Polyamine Metabolism": [
        "ODC1", "AMD1", "SRM", "SMS", "DHFR", "TYMS", "RRM1", "RRM2",
        "CAD", "UMPS", "PPAT", "GART", "NAMPT", "MAT2A",
    ],
}

SELENOCYSTEINE_GENE_PANEL: list[tuple[str, str]] = [
    # Selenocysteine Biosynthesis
    ("PSTK", "Selenocysteine Biosynthesis"),
    ("SEPSECS", "Selenocysteine Biosynthesis"),
    ("SEPHS2", "Selenocysteine Biosynthesis"),
    ("EEFSEC", "Selenocysteine Biosynthesis"),
    ("SECISBP2", "Selenocysteine Biosynthesis"),
    ("SCLY", "Selenocysteine Biosynthesis"),
    ("TRIT1", "Selenocysteine Biosynthesis"),
    # Selenoproteins & Thioredoxin
    ("GPX4", "Selenoproteins & Thioredoxin"),
    ("TXNRD1", "Selenoproteins & Thioredoxin"),
    ("TXNRD2", "Selenoproteins & Thioredoxin"),
    ("TXN", "Selenoproteins & Thioredoxin"),
    ("TXNDC17", "Selenoproteins & Thioredoxin"),
    ("GPX8", "Selenoproteins & Thioredoxin"),
    ("SELENOO", "Selenoproteins & Thioredoxin"),
    ("SELENOS", "Selenoproteins & Thioredoxin"),
    ("SELENOF", "Selenoproteins & Thioredoxin"),
    # Fe-S Cluster Biogenesis
    ("FXN", "Fe-S Cluster Biogenesis"),
    ("GLRX3", "Fe-S Cluster Biogenesis"),
    ("NFS1", "Fe-S Cluster Biogenesis"),
    ("ISCU", "Fe-S Cluster Biogenesis"),
    ("LYRM4", "Fe-S Cluster Biogenesis"),
    ("CIAO1", "Fe-S Cluster Biogenesis"),
    ("CIAO2B", "Fe-S Cluster Biogenesis"),
    ("MMS19", "Fe-S Cluster Biogenesis"),
    ("NUBP1", "Fe-S Cluster Biogenesis"),
    ("ABCB7", "Fe-S Cluster Biogenesis"),
    # Ferroptosis / GSH Defense
    ("SLC7A11", "Ferroptosis / GSH Defense"),
    ("AIFM2", "Ferroptosis / GSH Defense"),
    ("DHODH", "Ferroptosis / GSH Defense"),
    ("GCLC", "Ferroptosis / GSH Defense"),
    ("GCLM", "Ferroptosis / GSH Defense"),
    ("GSR", "Ferroptosis / GSH Defense"),
    ("NFE2L2", "Ferroptosis / GSH Defense"),
    ("KEAP1", "Ferroptosis / GSH Defense"),
    ("ACSL4", "Ferroptosis / GSH Defense"),
    ("TFRC", "Ferroptosis / GSH Defense"),
    # Mevalonate / CoQ10
    ("HMGCR", "Mevalonate / CoQ10"),
    ("HMGCS1", "Mevalonate / CoQ10"),
    ("GGPS1", "Mevalonate / CoQ10"),
    ("SQLE", "Mevalonate / CoQ10"),
    # Mesenchymal EMT
    ("ZEB2", "Mesenchymal EMT"),
    ("ZEB1", "Mesenchymal EMT"),
]

SELENO_CORE_GENES = ["PSTK", "SEPSECS", "EEFSEC", "SECISBP2", "TXNRD1", "GPX4"]

COUPLING_EXPRESSION_GENES = [
    "ZEB2", "ZEB1", "GPX4", "SLC7A11", "TXNRD1", "AIFM2",
    "ACSL4", "NFE2L2", "NFS1", "FXN", "GLRX3", "HMGCR", "PSTK", "SEPSECS",
]

# Curated 28-compound redox / ferroptosis / mevalonate panel.
REDOX_DRUG_PANEL: list[tuple[str, str, str]] = [
    # GPX4 direct inhibitors (tool compounds typically absent from PRISM Repurposing)
    ("RSL3", "GPX4 Direct Inhibitors (Tool)", "GPX4 covalent inhibitor"),
    ("ML210", "GPX4 Direct Inhibitors (Tool)", "GPX4 covalent inhibitor"),
    ("ML162", "GPX4 Direct Inhibitors (Tool)", "GPX4 covalent inhibitor"),
    ("FIN56", "GPX4 Direct Inhibitors (Tool)", "GPX4 degrader / SQS activator"),
    # System xc- / GSH depletion
    ("ERASTIN", "System xc- / GSH Depletion", "System xc- (SLC7A11) inhibitor"),
    ("SULFASALAZINE", "System xc- / GSH Depletion", "System xc- inhibitor (approved)"),
    ("SORAFENIB", "System xc- / GSH Depletion", "Multi-kinase / system xc- inhibitor"),
    ("BUTHIONINE-SULFOXIMINE", "System xc- / GSH Depletion", "GCLC / GSH synthesis inhibitor"),
    ("APR-246", "System xc- / GSH Depletion", "GSH depleter / mutant p53 reactivator"),
    # TXNRD1 / Thioredoxin / Redox
    ("AURANOFIN", "TXNRD1 / Thioredoxin / Redox", "TXNRD1/2 inhibitor (gold complex)"),
    ("PX-12", "TXNRD1 / Thioredoxin / Redox", "Thioredoxin-1 (TXN) inhibitor"),
    ("DISULFIRAM", "TXNRD1 / Thioredoxin / Redox", "ALDH / NPL4 / redox disruptor"),
    ("ELESCLOMOL", "TXNRD1 / Thioredoxin / Redox", "Copper ionophore / cuproptosis"),
    ("ALTRETAMINE", "TXNRD1 / Thioredoxin / Redox", "Lipid peroxide / GPX4 pathway"),
    ("EBSELEN", "TXNRD1 / Thioredoxin / Redox", "Organoselenium / GPX mimetic / TXNRD"),
    # Mevalonate / IPP / CoQ10 (Statins)
    ("PITAVASTATIN", "Mevalonate / IPP / CoQ10 (Statins)", "HMGCR inhibitor (lipophilic statin)"),
    ("FLUVASTATIN", "Mevalonate / IPP / CoQ10 (Statins)", "HMGCR inhibitor (lipophilic statin)"),
    ("SIMVASTATIN", "Mevalonate / IPP / CoQ10 (Statins)", "HMGCR inhibitor (lipophilic statin)"),
    ("ATORVASTATIN", "Mevalonate / IPP / CoQ10 (Statins)", "HMGCR inhibitor (lipophilic statin)"),
    ("LOVASTATIN", "Mevalonate / IPP / CoQ10 (Statins)", "HMGCR inhibitor (lipophilic statin)"),
    ("ROSUVASTATIN", "Mevalonate / IPP / CoQ10 (Statins)", "HMGCR inhibitor (hydrophilic statin)"),
    ("PRAVASTATIN", "Mevalonate / IPP / CoQ10 (Statins)", "HMGCR inhibitor (hydrophilic statin)"),
    # Iron chelators / endoperoxides / DHODH / RNR
    ("CICLOPIROX", "Iron / Endoperoxides / DHODH / RNR", "Iron chelator / RNR inhibitor"),
    ("DEFEROXAMINE-MESYLATE", "Iron / Endoperoxides / DHODH / RNR", "Iron chelator"),
    ("DEFERASIROX", "Iron / Endoperoxides / DHODH / RNR", "Iron chelator"),
    ("DIHYDROARTEMISININ", "Iron / Endoperoxides / DHODH / RNR", "Endoperoxide / ferroptosis inducer"),
    ("ARTESUNATE", "Iron / Endoperoxides / DHODH / RNR", "Endoperoxide / ferroptosis inducer"),
    ("TRIAPINE", "Iron / Endoperoxides / DHODH / RNR", "Iron-dependent RNR inhibitor"),
    ("BREQUINAR", "Iron / Endoperoxides / DHODH / RNR", "DHODH inhibitor"),
]


def _bh_fdr(pvals: np.ndarray | list[float], method: str = "fdr_bh") -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(arr)
    if np.any(finite):
        clipped = np.clip(arr[finite], 0.0, 1.0)
        _, adj, _, _ = multipletests(clipped, method=method)
        out[finite] = adj
    return out


def _hc3_adjust_matrix(
    matrix: pd.DataFrame,
    sarcoma_ids: list[str],
    control_ids: list[str],
    covariates_df: pd.DataFrame,
    *,
    use_proliferation: bool,
    min_sarcoma: int,
    min_control: int,
    fdr_method: str = "fdr_bh",
) -> pd.DataFrame:
    """Vectorized HC3 OLS adjustment (tech_adj & full_adj) for any models x features matrix."""
    out_cols = [
        "feature",
        "adj_n_sarcoma",
        "adj_n_control",
        "tech_adj_beta",
        "tech_adj_p",
        "tech_adj_fdr",
        "full_adj_beta",
        "full_adj_p",
        "full_adj_fdr",
    ]
    if matrix.empty or not sarcoma_ids or not control_ids:
        return pd.DataFrame(columns=out_cols)

    s_set = set(sarcoma_ids)
    c_set = set(control_ids)
    ordered_ids = [m for m in (sarcoma_ids + control_ids) if m in matrix.index and m in covariates_df.index]
    if not ordered_ids:
        return pd.DataFrame(columns=out_cols)

    cov_sub = covariates_df.loc[ordered_ids].copy()
    if use_proliferation:
        valid_cov = np.isfinite(cov_sub["proliferation_score"].to_numpy(dtype=np.float64))
        ordered_ids = [m for m, ok in zip(ordered_ids, valid_cov) if ok]
        cov_sub = cov_sub.loc[ordered_ids]

    ns_tot = sum(1 for m in ordered_ids if m in s_set)
    nc_tot = sum(1 for m in ordered_ids if m in c_set)
    if ns_tot < min_sarcoma or nc_tot < min_control:
        return pd.DataFrame(columns=out_cols)

    x_full = np.array([1.0 if m in s_set else 0.0 for m in ordered_ids], dtype=np.float64)
    Y_full = matrix.loc[ordered_ids].to_numpy(dtype=np.float64, copy=False)
    features = np.asarray(matrix.columns.astype(str))
    m_total = len(features)

    adj_ns = np.zeros(m_total, dtype=int)
    adj_nc = np.zeros(m_total, dtype=int)
    tech_beta = np.full(m_total, np.nan, dtype=np.float64)
    tech_p = np.full(m_total, np.nan, dtype=np.float64)
    full_beta = np.full(m_total, np.nan, dtype=np.float64)
    full_p = np.full(m_total, np.nan, dtype=np.float64)

    finite_mat = np.isfinite(Y_full)
    mask_groups: dict[bytes, list[int]] = {}
    for j in range(m_total):
        mask_groups.setdefault(finite_mat[:, j].tobytes(), []).append(j)

    for mask_bytes, col_indices in mask_groups.items():
        row_mask = np.frombuffer(mask_bytes, dtype=bool)
        x_grp = x_full[row_mask]
        ns = int(np.sum(x_grp == 1.0))
        nc = int(np.sum(x_grp == 0.0))
        idx_arr = np.asarray(col_indices, dtype=int)
        adj_ns[idx_arr] = ns
        adj_nc[idx_arr] = nc
        if ns < min_sarcoma or nc < min_control:
            continue
        Y_grp = Y_full[np.ix_(row_mask, idx_arr)]
        cov_grp = cov_sub.iloc[row_mask]

        Z_tech = _build_design_covariates(cov_grp, cat_cols=["growth_group"], use_proliferation=use_proliferation)
        tb, _, tp = fit_ols_hc3_batch(Y_grp, x_grp, Z_tech)
        tech_beta[idx_arr] = tb
        tech_p[idx_arr] = tp

        Z_full = _build_design_covariates(
            cov_grp,
            cat_cols=["growth_group", "age_group", "sex_group"],
            use_proliferation=use_proliferation,
        )
        fb, _, fp = fit_ols_hc3_batch(Y_grp, x_grp, Z_full)
        full_beta[idx_arr] = fb
        full_p[idx_arr] = fp

    return pd.DataFrame(
        {
            "feature": features,
            "adj_n_sarcoma": adj_ns,
            "adj_n_control": adj_nc,
            "tech_adj_beta": tech_beta,
            "tech_adj_p": tech_p,
            "tech_adj_fdr": _bh_fdr(tech_p, method=fdr_method),
            "full_adj_beta": full_beta,
            "full_adj_p": full_p,
            "full_adj_fdr": _bh_fdr(full_p, method=fdr_method),
        }
    )


def _classify_confounder(
    mean_diff: float,
    unadj_p: float,
    tech_beta: float,
    tech_p: float,
    full_beta: float,
    full_p: float,
    full_fdr: float,
    *,
    fdr_threshold: float,
    robust_p_threshold: float,
) -> str:
    if not np.isfinite(mean_diff) or mean_diff >= 0.0:
        return "Not Evaluated"
    if not (np.isfinite(tech_p) and np.isfinite(full_p)):
        return "Not Evaluated"
    if not np.isfinite(unadj_p) or unadj_p >= robust_p_threshold:
        return "Not Significant (Unadjusted)"
    tech_ok = np.isfinite(tech_beta) and tech_beta < 0.0 and tech_p < robust_p_threshold
    if not tech_ok:
        return "Confounded (Growth/Prolif)"
    if np.isfinite(full_beta) and full_beta < 0.0 and np.isfinite(full_fdr) and full_fdr < fdr_threshold:
        return "Robust (Full-Adj FDR)"
    if np.isfinite(full_beta) and full_beta < 0.0 and full_p < robust_p_threshold:
        return "Robust (Full-Adj Nominal)"
    return "Tech-Robust / Age-Shared"


def _compute_pathway_enrichment(
    crispr_df: pd.DataFrame,
    sym_to_col: dict[str, str],
    cohort_defs: list[tuple[str, list[str]]],
    control_ids: list[str],
    common_essentials: set[str],
    covariates_df: pd.DataFrame,
    use_proliferation: bool,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute curated pathway MWU + Fisher ORA + HC3-adjusted pathway score enrichment."""
    p_cfg = config.statistics.pathways
    fdr_thr = config.statistics.fdr_threshold
    fdr_method = config.statistics.fdr_method
    ce_upper = {g.strip().upper() for g in common_essentials}

    # Build per-model pathway score matrix once.
    pw_score_dict: dict[str, np.ndarray] = {}
    pw_genes_present: dict[str, list[str]] = {}
    for pw_name, genes in CURATED_PATHWAYS.items():
        cols = [sym_to_col[g.upper()] for g in dict.fromkeys(genes) if g.upper() in sym_to_col]
        if len(cols) < p_cfg.min_pathway_genes:
            continue
        pw_genes_present[pw_name] = [parse_gene_column(c)[0] for c in cols]
        arr = crispr_df[cols].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            pw_score_dict[pw_name] = np.nanmean(arr, axis=1)

    pw_score_df = pd.DataFrame(pw_score_dict, index=crispr_df.index) if pw_score_dict else pd.DataFrame(index=crispr_df.index)

    all_rows: list[dict[str, Any]] = []
    cohort_all_stats: dict[str, pd.DataFrame] = {}

    for slug, s_ids in cohort_defs:
        min_s = 3 if slug in {"fp_rms", "fn_rms"} else config.cohort.min_samples_sarcoma
        min_c = config.cohort.min_samples_control
        s_valid = [m for m in s_ids if m in crispr_df.index]
        c_valid = [m for m in control_ids if m in crispr_df.index]
        if len(s_valid) < min_s or len(c_valid) < min_c:
            continue

        all_stats = compute_group_statistics(
            crispr_df,
            s_valid,
            c_valid,
            min_samples_sarcoma=min_s,
            min_samples_control=min_c,
            fdr_method=fdr_method,
        )
        if all_stats.empty:
            continue
        parsed = [parse_gene_column(c) for c in all_stats["feature"].astype(str)]
        all_stats["gene_symbol"] = [p[0] for p in parsed]
        all_stats["is_common_essential"] = all_stats["gene_symbol"].isin(ce_upper)
        cohort_all_stats[slug] = all_stats

        # Non-CE view with BH FDR recomputed strictly on non-CE features (matches Step 3).
        non_ce_stats = all_stats[~all_stats["is_common_essential"]].copy()
        non_ce_stats["fdr"] = _bh_fdr(non_ce_stats["p_value"].to_numpy(dtype=np.float64), method=fdr_method)

        # Pathway score Welch t-test & HC3 adjustment.
        score_stats = compute_group_statistics(
            pw_score_df,
            s_valid,
            c_valid,
            min_samples_sarcoma=min_s,
            min_samples_control=min_c,
            fdr_method=fdr_method,
        ).set_index("feature") if not pw_score_df.empty else pd.DataFrame()

        score_hc3 = _hc3_adjust_matrix(
            pw_score_df,
            s_valid,
            c_valid,
            covariates_df,
            use_proliferation=use_proliferation,
            min_sarcoma=min(config.statistics.confounders.min_samples_sarcoma, max(3, len(s_valid))),
            min_control=min(config.statistics.confounders.min_samples_control, max(10, len(c_valid))),
            fdr_method=fdr_method,
        ).set_index("feature") if not pw_score_df.empty else pd.DataFrame()

        # Precompute background sets for ORA & MWU.
        sig_all_neg = (all_stats["fdr"] < fdr_thr) & (all_stats["mean_diff"] < 0.0)
        sig_nce_neg = (non_ce_stats["fdr"] < fdr_thr) & (non_ce_stats["mean_diff"] < 0.0)
        total_all = len(all_stats)
        total_sig_all = int(sig_all_neg.sum())
        total_nce = len(non_ce_stats)
        total_sig_nce = int(sig_nce_neg.sum())

        cohort_rows: list[dict[str, Any]] = []
        for pw_name, g_list in pw_genes_present.items():
            g_set = set(g_list)
            in_all = all_stats["gene_symbol"].isin(g_set)
            n_all = int(in_all.sum())
            if n_all < p_cfg.min_pathway_genes:
                continue

            sub_all = all_stats[in_all]
            bg_all = all_stats[~in_all]
            t_in_all = sub_all["t_stat"].to_numpy(dtype=np.float64)
            t_bg_all = bg_all["t_stat"].to_numpy(dtype=np.float64)
            t_in_all = t_in_all[np.isfinite(t_in_all)]
            t_bg_all = t_bg_all[np.isfinite(t_bg_all)]
            mwu_incl_p = float(stats.mannwhitneyu(t_in_all, t_bg_all, alternative="less").pvalue) if (len(t_in_all) > 0 and len(t_bg_all) > 0) else np.nan

            k_all = int((in_all & sig_all_neg).sum())
            table_all = [[k_all, n_all - k_all], [total_sig_all - k_all, (total_all - n_all) - (total_sig_all - k_all)]]
            ora_incl_p = float(stats.fisher_exact(table_all, alternative="greater").pvalue) if total_all > 0 else np.nan

            # Non-CE view
            in_nce = non_ce_stats["gene_symbol"].isin(g_set)
            n_nce = int(in_nce.sum())
            n_ce = n_all - n_nce
            if n_nce >= 2:
                t_in_nce = non_ce_stats.loc[in_nce, "t_stat"].to_numpy(dtype=np.float64)
                t_bg_nce = non_ce_stats.loc[~in_nce, "t_stat"].to_numpy(dtype=np.float64)
                t_in_nce = t_in_nce[np.isfinite(t_in_nce)]
                t_bg_nce = t_bg_nce[np.isfinite(t_bg_nce)]
                mwu_nce_p = float(stats.mannwhitneyu(t_in_nce, t_bg_nce, alternative="less").pvalue) if (len(t_in_nce) > 0 and len(t_bg_nce) > 0) else np.nan
                k_nce = int((in_nce & sig_nce_neg).sum())
                table_nce = [[k_nce, n_nce - k_nce], [total_sig_nce - k_nce, (total_nce - n_nce) - (total_sig_nce - k_nce)]]
                ora_nce_p = float(stats.fisher_exact(table_nce, alternative="greater").pvalue) if total_nce > 0 else np.nan
            else:
                mwu_nce_p, k_nce, ora_nce_p = np.nan, 0, np.nan

            le_df = sub_all[(sub_all["mean_diff"] < 0.0) & (sub_all["p_value"] < 0.05)].sort_values("t_stat").head(6)
            le_genes = [f"{r.gene_symbol}*" if r.is_common_essential else r.gene_symbol for r in le_df.itertuples(index=False)]

            s_row = score_stats.loc[pw_name] if (not score_stats.empty and pw_name in score_stats.index) else None
            h_row = score_hc3.loc[pw_name] if (not score_hc3.empty and pw_name in score_hc3.index) else None

            cohort_rows.append(
                {
                    "subtype": slug,
                    "pathway": pw_name,
                    "n_sarcoma": len(s_valid),
                    "n_control": len(c_valid),
                    "n_genes_total": n_all,
                    "n_genes_non_ce": n_nce,
                    "n_genes_ce": n_ce,
                    "n_sig_neg_incl_ce": k_all,
                    "n_sig_neg_non_ce": k_nce,
                    "mwu_incl_ce_p": mwu_incl_p,
                    "mwu_non_ce_p": mwu_nce_p,
                    "ora_incl_ce_p": ora_incl_p,
                    "ora_non_ce_p": ora_nce_p,
                    "score_sarcoma_mean": float(s_row["sarcoma_mean"]) if s_row is not None else np.nan,
                    "score_control_mean": float(s_row["control_mean"]) if s_row is not None else np.nan,
                    "score_mean_diff": float(s_row["mean_diff"]) if s_row is not None else np.nan,
                    "score_p": float(s_row["p_value"]) if s_row is not None else np.nan,
                    "adj_n_sarcoma": int(h_row["adj_n_sarcoma"]) if h_row is not None else 0,
                    "tech_adj_beta": float(h_row["tech_adj_beta"]) if h_row is not None else np.nan,
                    "tech_adj_p": float(h_row["tech_adj_p"]) if h_row is not None else np.nan,
                    "full_adj_beta": float(h_row["full_adj_beta"]) if h_row is not None else np.nan,
                    "full_adj_p": float(h_row["full_adj_p"]) if h_row is not None else np.nan,
                    "leading_edge_genes": ", ".join(le_genes),
                }
            )

        if cohort_rows:
            cdf = pd.DataFrame(cohort_rows)
            cdf["mwu_incl_ce_fdr"] = _bh_fdr(cdf["mwu_incl_ce_p"].to_numpy(dtype=np.float64), method=fdr_method)
            cdf["mwu_non_ce_fdr"] = _bh_fdr(cdf["mwu_non_ce_p"].to_numpy(dtype=np.float64), method=fdr_method)
            cdf["ora_incl_ce_fdr"] = _bh_fdr(cdf["ora_incl_ce_p"].to_numpy(dtype=np.float64), method=fdr_method)
            cdf["ora_non_ce_fdr"] = _bh_fdr(cdf["ora_non_ce_p"].to_numpy(dtype=np.float64), method=fdr_method)
            cdf["score_fdr"] = _bh_fdr(cdf["score_p"].to_numpy(dtype=np.float64), method=fdr_method)
            cdf["full_adj_fdr"] = _bh_fdr(cdf["full_adj_p"].to_numpy(dtype=np.float64), method=fdr_method)
            all_rows.extend(cdf.to_dict(orient="records"))

    out_cols = [
        "subtype",
        "pathway",
        "n_sarcoma",
        "n_control",
        "n_genes_total",
        "n_genes_non_ce",
        "n_genes_ce",
        "n_sig_neg_incl_ce",
        "n_sig_neg_non_ce",
        "mwu_incl_ce_p",
        "mwu_incl_ce_fdr",
        "mwu_non_ce_p",
        "mwu_non_ce_fdr",
        "ora_incl_ce_p",
        "ora_incl_ce_fdr",
        "ora_non_ce_p",
        "ora_non_ce_fdr",
        "score_sarcoma_mean",
        "score_control_mean",
        "score_mean_diff",
        "score_p",
        "score_fdr",
        "adj_n_sarcoma",
        "tech_adj_beta",
        "tech_adj_p",
        "full_adj_beta",
        "full_adj_p",
        "full_adj_fdr",
        "leading_edge_genes",
    ]
    if not all_rows:
        return pd.DataFrame(columns=out_cols), cohort_all_stats
    res = pd.DataFrame(all_rows)[out_cols].sort_values(
        by=["subtype", "mwu_incl_ce_p", "score_mean_diff"], ascending=[True, True, True], na_position="last"
    ).reset_index(drop=True)
    return res, cohort_all_stats


def _build_selenocysteine_gene_table(
    crispr_df: pd.DataFrame,
    sym_to_col: dict[str, str],
    pan_ids: list[str],
    control_ids: list[str],
    cohort_all_stats: dict[str, pd.DataFrame],
    common_essentials: set[str],
    covariates_df: pd.DataFrame,
    use_proliferation: bool,
    config: PipelineConfig,
) -> pd.DataFrame:
    ce_upper = {g.strip().upper() for g in common_essentials}
    pan_stats = cohort_all_stats.get("pan_sarcoma", pd.DataFrame())
    pan_by_sym = pan_stats.set_index("gene_symbol") if not pan_stats.empty else pd.DataFrame()

    # Genome-wide HC3 OLS on full crispr_matrix (including Common Essentials like GPX4!)
    hc3_all = _hc3_adjust_matrix(
        crispr_df,
        pan_ids,
        control_ids,
        covariates_df,
        use_proliferation=use_proliferation,
        min_sarcoma=config.statistics.confounders.min_samples_sarcoma,
        min_control=config.statistics.confounders.min_samples_control,
        fdr_method=config.statistics.fdr_method,
    )
    hc3_by_col = hc3_all.set_index("feature") if not hc3_all.empty else pd.DataFrame()

    sub_slugs = [s for s in cohort_all_stats.keys() if s != "pan_sarcoma"]
    sub_maps = {s: cohort_all_stats[s].set_index("gene_symbol")["sarcoma_mean"].to_dict() for s in sub_slugs}

    rows: list[dict[str, Any]] = []
    for sym, module in SELENOCYSTEINE_GENE_PANEL:
        col = sym_to_col.get(sym.upper())
        if not col:
            continue
        p_row = pan_by_sym.loc[sym] if (not pan_by_sym.empty and sym in pan_by_sym.index) else None
        h_row = hc3_by_col.loc[col] if (not hc3_by_col.empty and col in hc3_by_col.index) else None
        unadj_diff = float(p_row["mean_diff"]) if p_row is not None else np.nan
        unadj_p = float(p_row["p_value"]) if p_row is not None else np.nan
        tb = float(h_row["tech_adj_beta"]) if h_row is not None else np.nan
        tp = float(h_row["tech_adj_p"]) if h_row is not None else np.nan
        fb = float(h_row["full_adj_beta"]) if h_row is not None else np.nan
        fp = float(h_row["full_adj_p"]) if h_row is not None else np.nan
        ffdr = float(h_row["full_adj_fdr"]) if h_row is not None else np.nan
        c_status = _classify_confounder(
            unadj_diff,
            unadj_p,
            tb,
            tp,
            fb,
            fp,
            ffdr,
            fdr_threshold=config.statistics.fdr_threshold,
            robust_p_threshold=config.statistics.confounders.robust_p_threshold,
        )
        row: dict[str, Any] = {
            "gene_symbol": sym,
            "module": module,
            "is_common_essential": sym.upper() in ce_upper,
            "sarcoma_mean": float(p_row["sarcoma_mean"]) if p_row is not None else np.nan,
            "control_mean": float(p_row["control_mean"]) if p_row is not None else np.nan,
            "mean_diff": float(p_row["mean_diff"]) if p_row is not None else np.nan,
            "p_value": unadj_p,
            "fdr_all_genes": float(p_row["fdr"]) if p_row is not None else np.nan,
            "tech_adj_beta": tb,
            "tech_adj_p": tp,
            "full_adj_beta": fb,
            "full_adj_p": fp,
            "full_adj_fdr": ffdr,
            "confounder_status": c_status,
        }
        for s in sub_slugs:
            row[f"mean_{s}"] = float(sub_maps[s][sym]) if sym in sub_maps[s] else np.nan
        rows.append(row)

    if not rows:
        base_cols = [
            "gene_symbol",
            "module",
            "is_common_essential",
            "sarcoma_mean",
            "control_mean",
            "mean_diff",
            "p_value",
            "fdr_all_genes",
            "tech_adj_beta",
            "tech_adj_p",
            "full_adj_beta",
            "full_adj_p",
            "full_adj_fdr",
            "confounder_status",
        ]
        return pd.DataFrame(columns=base_cols + [f"mean_{s}" for s in sub_slugs])
    return pd.DataFrame(rows).sort_values(by=["p_value", "mean_diff"], ascending=[True, True], na_position="last").reset_index(drop=True)


def _build_redox_drug_audit(results_dir: Path) -> pd.DataFrame:
    pan_path = results_dir / "drug_candidates_all_pan_sarcoma.csv"
    pan_df = pd.read_csv(pan_path, low_memory=False) if pan_path.exists() else pd.DataFrame()
    if not pan_df.empty and "drug_name" in pan_df.columns:
        pan_df = pan_df.copy()
        pan_df["_norm"] = pan_df["drug_name"].map(normalize_drug_name)
    else:
        pan_df = pd.DataFrame()

    # Subtype best hit scan
    sub_dfs: dict[str, pd.DataFrame] = {}
    for p in sorted(results_dir.glob("drug_candidates_all_*.csv")):
        slug = p.stem.removeprefix("drug_candidates_all_")
        if slug == "pan_sarcoma":
            continue
        sdf = pd.read_csv(p, low_memory=False)
        if not sdf.empty and "drug_name" in sdf.columns:
            sdf["_norm"] = sdf["drug_name"].map(normalize_drug_name)
            sub_dfs[slug] = sdf

    rows: list[dict[str, Any]] = []
    for drug_name, group, mechanism_note in REDOX_DRUG_PANEL:
        norm = normalize_drug_name(drug_name)
        hit = pan_df[pan_df["_norm"] == norm] if not pan_df.empty else pd.DataFrame()
        if hit.empty:
            # Check if present in any subtype CSV
            any_hit = pd.DataFrame()
            for slug, sdf in sub_dfs.items():
                sh = sdf[sdf["_norm"] == norm]
                if not sh.empty:
                    any_hit = sh
                    break
            if any_hit.empty:
                rows.append(
                    {
                        "drug_name": drug_name,
                        "group": group,
                        "mechanism_note": mechanism_note,
                        "in_prism_library": False,
                        "clinical_phase_norm": "",
                        "pan_mean_diff": np.nan,
                        "pan_p_value": np.nan,
                        "pan_fdr": np.nan,
                        "sec_ic50_uM": np.nan,
                        "pk_feasibility_tier": "",
                        "confounder_status": "",
                        "best_subtype": "",
                        "best_subtype_mean_diff": np.nan,
                        "best_subtype_fdr": np.nan,
                        "note": "Not in PRISM Repurposing 24Q2 library; requires direct wet-lab screening",
                    }
                )
                continue
            r = any_hit.sort_values("mean_diff").iloc[0]
            in_pan = False
        else:
            r = hit.sort_values("mean_diff").iloc[0]
            in_pan = True

        best_slug = ""
        best_diff = np.nan
        best_fdr = np.nan
        for slug, sdf in sub_dfs.items():
            sh = sdf[sdf["_norm"] == norm]
            if not sh.empty:
                sr = sh.sort_values("mean_diff").iloc[0]
                d_val = pd.to_numeric(sr.get("mean_diff"), errors="coerce")
                if pd.notna(d_val) and (pd.isna(best_diff) or float(d_val) < float(best_diff)):
                    best_slug = slug
                    best_diff = float(d_val)
                    f_val = pd.to_numeric(sr.get("fdr"), errors="coerce")
                    best_fdr = float(f_val) if pd.notna(f_val) else np.nan

        rows.append(
            {
                "drug_name": str(r.get("drug_name", drug_name)),
                "group": group,
                "mechanism_note": mechanism_note,
                "in_prism_library": True,
                "clinical_phase_norm": str(r.get("clinical_phase_norm", "") or ""),
                "pan_mean_diff": float(r["mean_diff"]) if (in_pan and pd.notna(r.get("mean_diff"))) else np.nan,
                "pan_p_value": float(r["p_value"]) if (in_pan and pd.notna(r.get("p_value"))) else np.nan,
                "pan_fdr": float(r["fdr"]) if (in_pan and pd.notna(r.get("fdr"))) else np.nan,
                "sec_ic50_uM": float(r["sec_ic50_sarcoma_median_uM"]) if pd.notna(r.get("sec_ic50_sarcoma_median_uM")) else np.nan,
                "pk_feasibility_tier": str(r.get("pk_feasibility_tier", "") or ""),
                "confounder_status": str(r.get("confounder_status", "") or ""),
                "best_subtype": best_slug,
                "best_subtype_mean_diff": best_diff,
                "best_subtype_fdr": best_fdr,
                "note": "" if in_pan else "Absent in pan_sarcoma (insufficient n)",
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["in_prism_library", "pan_mean_diff"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)


def _compute_seleno_couplings(
    crispr_df: pd.DataFrame,
    sym_to_col: dict[str, str],
    pan_crispr_ids: list[str],
    expr_df: pd.DataFrame,
    prism_df: pd.DataFrame,
    results_dir: Path,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Correlate per-line seleno_core_score with expression markers & clinical-stage PRISM drugs."""
    p_cfg = config.statistics.pathways
    core_cols = [sym_to_col[g] for g in SELENO_CORE_GENES if g in sym_to_col]
    out_cols = [
        "coupling_type",
        "feature",
        "display_name",
        "clinical_phase_norm",
        "moa",
        "n_samples",
        "spearman_rho",
        "p_value",
        "fdr",
        "interpretation",
    ]
    if len(core_cols) < 2:
        return pd.DataFrame(columns=out_cols)

    s_ids = [m for m in pan_crispr_ids if m in crispr_df.index]
    if len(s_ids) < p_cfg.min_corr_samples:
        return pd.DataFrame(columns=out_cols)

    with np.errstate(all="ignore"):
        core_score = pd.Series(
            np.nanmean(crispr_df.loc[s_ids, core_cols].to_numpy(dtype=np.float64), axis=1),
            index=s_ids,
            dtype=float,
        )

    rows: list[dict[str, Any]] = []

    # 1. Expression marker coupling (negative rho = high expr -> more negative core_score = stronger dependency)
    if not expr_df.empty:
        expr_rows: list[dict[str, Any]] = []
        for g in COUPLING_EXPRESSION_GENES:
            gu = g.upper()
            if gu not in expr_df.columns:
                continue
            common = [m for m in s_ids if m in expr_df.index]
            if len(common) < p_cfg.min_corr_samples:
                continue
            x = pd.to_numeric(expr_df.loc[common, gu], errors="coerce").to_numpy(dtype=np.float64)
            y = core_score.loc[common].to_numpy(dtype=np.float64)
            mask = np.isfinite(x) & np.isfinite(y)
            if int(mask.sum()) < p_cfg.min_corr_samples or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
                continue
            rho, pval = stats.spearmanr(x[mask], y[mask])
            interp = "High expr -> stronger dep" if rho < 0 else "High expr -> resistance"
            expr_rows.append(
                {
                    "coupling_type": "expression",
                    "feature": gu,
                    "display_name": gu,
                    "clinical_phase_norm": "",
                    "moa": "",
                    "n_samples": int(mask.sum()),
                    "spearman_rho": float(rho),
                    "p_value": float(pval),
                    "interpretation": interp,
                }
            )
        if expr_rows:
            edf = pd.DataFrame(expr_rows)
            edf["fdr"] = _bh_fdr(edf["p_value"].to_numpy(dtype=np.float64), method=config.statistics.fdr_method)
            rows.extend(edf.to_dict(orient="records"))

    # 2. Clinical-stage / Redox panel PRISM drug coupling
    # Sign: positive rho = more negative seleno_core_score (stronger dependency) -> more negative PRISM viability (more sensitive)
    if not prism_df.empty:
        pan_drug_path = results_dir / "drug_candidates_all_pan_sarcoma.csv"
        allowed_phases = {p.strip().lower() for p in p_cfg.include_clinical_phases}
        redox_norms = {normalize_drug_name(d[0]) for d in REDOX_DRUG_PANEL}
        drug_meta: dict[str, dict[str, str]] = {}
        if pan_drug_path.exists():
            ddf = pd.read_csv(pan_drug_path, low_memory=False)
            for _, dr in ddf.iterrows():
                ck = str(dr.get("compound_key", "") or "")
                dn = str(dr.get("drug_name", "") or "")
                ph = str(dr.get("clinical_phase_norm", "") or "")
                if not ck or ck not in prism_df.columns:
                    continue
                if ph.strip().lower() in allowed_phases or normalize_drug_name(dn) in redox_norms:
                    drug_meta[ck] = {
                        "drug_name": dn,
                        "clinical_phase_norm": ph,
                        "moa": str(dr.get("moa", "") or ""),
                    }
        else:
            for ck in prism_df.columns:
                drug_meta[str(ck)] = {"drug_name": str(ck), "clinical_phase_norm": "", "moa": ""}

        common_d = [m for m in s_ids if m in prism_df.index]
        if len(common_d) >= p_cfg.min_corr_samples and drug_meta:
            y_all = core_score.loc[common_d].to_numpy(dtype=np.float64)
            drug_rows: list[dict[str, Any]] = []
            for ck, dm in drug_meta.items():
                x = pd.to_numeric(prism_df.loc[common_d, ck], errors="coerce").to_numpy(dtype=np.float64)
                mask = np.isfinite(x) & np.isfinite(y_all)
                n_ok = int(mask.sum())
                if n_ok < p_cfg.min_corr_samples or np.std(x[mask]) == 0 or np.std(y_all[mask]) == 0:
                    continue
                rho, pval = stats.spearmanr(x[mask], y_all[mask])
                interp = "Co-sensitive (dep -> sensitive)" if rho > 0 else "Inverse (dep -> resistant)"
                drug_rows.append(
                    {
                        "coupling_type": "prism_drug",
                        "feature": ck,
                        "display_name": dm["drug_name"],
                        "clinical_phase_norm": dm["clinical_phase_norm"],
                        "moa": dm["moa"],
                        "n_samples": n_ok,
                        "spearman_rho": float(rho),
                        "p_value": float(pval),
                        "interpretation": interp,
                    }
                )
            if drug_rows:
                ddf_out = pd.DataFrame(drug_rows)
                ddf_out["fdr"] = _bh_fdr(ddf_out["p_value"].to_numpy(dtype=np.float64), method=config.statistics.fdr_method)
                rows.extend(ddf_out.to_dict(orient="records"))

    if not rows:
        return pd.DataFrame(columns=out_cols)
    res = pd.DataFrame(rows)[out_cols].sort_values(
        by=["coupling_type", "p_value"], ascending=[True, True], na_position="last"
    ).reset_index(drop=True)
    return res


def run_analyze_pathways(config: PipelineConfig, base_dir: Path) -> dict[str, Any]:
    """Execute Step 4h: Curated pathway enrichment & selenocysteine/GPX4/redox deep-dive."""
    base_dir = Path(base_dir)
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    audit_path = processed_dir / "pathway_audit.json"

    p_cfg = config.statistics.pathways
    if not p_cfg.enabled:
        if audit_path.exists():
            audit_path.unlink()
        logger.info("Pathway step skipped (enabled=False).")
        return {}

    crispr_path = processed_dir / "crispr_matrix.csv"
    prism_path = processed_dir / "prism_matrix.csv"
    summary_path = processed_dir / "preprocess_summary.json"
    model_path = raw_dir / (config.data.files.model.filename or "Model.csv")
    if not crispr_path.exists() or not summary_path.exists():
        if audit_path.exists():
            audit_path.unlink()
        logger.warning("Pathway step skipped: missing crispr_matrix.csv or preprocess_summary.json.")
        return {}

    crispr_df = pd.read_csv(crispr_path, index_col=0)
    prism_df = pd.read_csv(prism_path, index_col=0) if prism_path.exists() else pd.DataFrame()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_df = pd.read_csv(model_path, low_memory=False) if model_path.exists() else pd.DataFrame(columns=["ModelID"])

    sym_to_col: dict[str, str] = {}
    for col in crispr_df.columns:
        sym, _ = parse_gene_column(col)
        if sym not in sym_to_col:
            sym_to_col[sym] = str(col)

    c_cohort = summary.get("cohorts", {}).get("crispr", {})
    subtypes_meta = c_cohort.get("subtypes", {})
    control_ids = list(c_cohort.get("control_ids", []))
    common_essentials = set(summary.get("common_essentials", []))

    cohort_defs: list[tuple[str, list[str]]] = []
    for slug in sorted(subtypes_meta.keys(), key=lambda s: (0 if s == "pan_sarcoma" else 1, s)):
        cohort_defs.append((slug, list(subtypes_meta[slug].get("model_ids", []))))

    # Add fp_rms and fn_rms cohorts if fusion catalog exists.
    fusion_cat_path = results_dir / "fusion_cell_line_catalog.csv"
    if fusion_cat_path.exists():
        fcat = pd.read_csv(fusion_cat_path, low_memory=False)
        rms_c_set = set(subtypes_meta.get("rhabdomyosarcoma", {}).get("model_ids", [])) or set(crispr_df.index.astype(str))
        fp_ids = [m for m in fcat.loc[fcat["rms_fusion_group"] == "FP-RMS", "ModelID"].astype(str) if m in rms_c_set]
        fn_ids = [m for m in fcat.loc[fcat["rms_fusion_group"] == "FN-RMS", "ModelID"].astype(str) if m in rms_c_set]
        if len(fp_ids) >= config.statistics.fusions.min_samples_fusion_group:
            cohort_defs.append(("fp_rms", fp_ids))
        if len(fn_ids) >= config.statistics.fusions.min_samples_fusion_group:
            cohort_defs.append(("fn_rms", fn_ids))

    # Load only proliferation genes + coupling expression markers (fast, low memory).
    expr_df = pd.DataFrame()
    expr_filename = config.data.files.omics_expression.filename
    if expr_filename and (raw_dir / expr_filename).exists():
        needed_expr_genes = list(dict.fromkeys([*config.statistics.confounders.proliferation_genes, *COUPLING_EXPRESSION_GENES]))
        expr_df = load_omics_gene_matrix(raw_dir / expr_filename, genes=needed_expr_genes)

    all_model_ids = list(dict.fromkeys(list(crispr_df.index.astype(str))))
    prolif_score = compute_proliferation_score(
        expr_df,
        all_model_ids,
        config.statistics.confounders.proliferation_genes,
    ) if not expr_df.empty else None
    use_prolif = bool(prolif_score is not None and np.isfinite(prolif_score.to_numpy(dtype=np.float64)).sum() >= 20)
    covariates_df = build_model_covariates(model_df, all_model_ids, proliferation_score=prolif_score)

    # Part A: Pathway enrichment
    enrich_df, cohort_all_stats = _compute_pathway_enrichment(
        crispr_df,
        sym_to_col,
        cohort_defs,
        control_ids,
        common_essentials,
        covariates_df,
        use_prolif,
        config,
    )
    enrich_path = results_dir / "pathway_enrichment_crispr.csv"
    enrich_df.to_csv(enrich_path, index=False)

    # Part B: Selenocysteine / Redox / Fe-S / Ferroptosis / EMT gene table
    pan_ids = list(subtypes_meta.get("pan_sarcoma", {}).get("model_ids", []))
    seleno_df = _build_selenocysteine_gene_table(
        crispr_df,
        sym_to_col,
        pan_ids,
        control_ids,
        cohort_all_stats,
        common_essentials,
        covariates_df,
        use_prolif,
        config,
    )
    seleno_path = results_dir / "pathway_selenocysteine_genes.csv"
    seleno_df.to_csv(seleno_path, index=False)

    # Part C: Redox / Ferroptosis / Mevalonate PRISM drug audit
    redox_drugs_df = _build_redox_drug_audit(results_dir)
    redox_drugs_path = results_dir / "pathway_redox_drugs.csv"
    redox_drugs_df.to_csv(redox_drugs_path, index=False)

    # Part D: Selenocysteine/GPX4 core vulnerability coupling
    couplings_df = _compute_seleno_couplings(
        crispr_df,
        sym_to_col,
        pan_ids,
        expr_df,
        prism_df,
        results_dir,
        config,
    )
    couplings_path = results_dir / "pathway_seleno_drug_correlations.csv"
    couplings_df.to_csv(couplings_path, index=False)

    # Audit summary
    pan_pw = enrich_df[enrich_df["subtype"] == "pan_sarcoma"] if not enrich_df.empty else pd.DataFrame()
    top_enriched = [
        {
            "pathway": str(r["pathway"]),
            "score_mean_diff": float(r["score_mean_diff"]) if pd.notna(r["score_mean_diff"]) else None,
            "mwu_incl_ce_fdr": float(r["mwu_incl_ce_fdr"]) if pd.notna(r["mwu_incl_ce_fdr"]) else None,
            "mwu_non_ce_fdr": float(r["mwu_non_ce_fdr"]) if pd.notna(r["mwu_non_ce_fdr"]) else None,
            "full_adj_p": float(r["full_adj_p"]) if pd.notna(r["full_adj_p"]) else None,
        }
        for _, r in pan_pw.head(6).iterrows()
    ]
    gpx4_info: dict[str, Any] = {}
    if not seleno_df.empty and "GPX4" in set(seleno_df["gene_symbol"]):
        gr = seleno_df[seleno_df["gene_symbol"] == "GPX4"].iloc[0]
        gpx4_info = {
            "is_common_essential": bool(gr["is_common_essential"]),
            "sarcoma_mean": float(gr["sarcoma_mean"]) if pd.notna(gr["sarcoma_mean"]) else None,
            "control_mean": float(gr["control_mean"]) if pd.notna(gr["control_mean"]) else None,
            "mean_diff": float(gr["mean_diff"]) if pd.notna(gr["mean_diff"]) else None,
            "p_value": float(gr["p_value"]) if pd.notna(gr["p_value"]) else None,
            "full_adj_p": float(gr["full_adj_p"]) if pd.notna(gr["full_adj_p"]) else None,
            "confounder_status": str(gr["confounder_status"]),
        }

    audit: dict[str, Any] = {
        "enabled": True,
        "n_pathways_defined": len(CURATED_PATHWAYS),
        "n_cohorts_evaluated": len(cohort_all_stats),
        "use_proliferation_covariate": use_prolif,
        "top_pan_sarcoma_pathways": top_enriched,
        "gpx4_summary": gpx4_info,
        "n_seleno_panel_genes": int(len(seleno_df)),
        "n_redox_drugs_total": int(len(redox_drugs_df)),
        "n_redox_drugs_in_prism": int(redox_drugs_df["in_prism_library"].sum()) if not redox_drugs_df.empty else 0,
        "n_redox_drugs_absent_tool": int((~redox_drugs_df["in_prism_library"]).sum()) if not redox_drugs_df.empty else 0,
        "n_couplings_expression": int((couplings_df["coupling_type"] == "expression").sum()) if not couplings_df.empty else 0,
        "n_couplings_prism_drug": int((couplings_df["coupling_type"] == "prism_drug").sum()) if not couplings_df.empty else 0,
        "seleno_core_genes_used": [g for g in SELENO_CORE_GENES if g in sym_to_col],
        "output_files": {
            "enrichment": enrich_path.name,
            "selenocysteine_genes": seleno_path.name,
            "redox_drugs": redox_drugs_path.name,
            "seleno_couplings": couplings_path.name,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Pathway analysis complete: %d cohorts, %d seleno panel genes, %d/%d redox drugs in PRISM, %d couplings.",
        audit["n_cohorts_evaluated"],
        audit["n_seleno_panel_genes"],
        audit["n_redox_drugs_in_prism"],
        audit["n_redox_drugs_total"],
        len(couplings_df),
    )
    return audit
