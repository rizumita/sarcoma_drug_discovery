"""Unit tests for Step 3 vectorized statistics and CRISPR target analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from sarcoma_drug_discovery.analyze_targets import (
    analyze_targets_for_subtype,
    compute_group_statistics,
)
from tests.conftest import build_test_config


def test_vectorized_welch_matches_scipy() -> None:
    rng = np.random.default_rng(123)
    s_ids = [f"S{i}" for i in range(8)]
    c_ids = [f"C{i}" for i in range(30)]
    data = {
        "G_SIG": np.concatenate([rng.normal(-1.0, 0.2, 8), rng.normal(0.0, 0.3, 30)]),
        "G_NULL": rng.normal(0.0, 0.5, 38),
        "G_CONST": np.full(38, 0.25),
        "G_NAN": np.full(38, np.nan),
    }
    # Inject NaNs into G_SIG
    data["G_SIG"][0] = np.nan
    data["G_SIG"][10] = np.nan
    mat = pd.DataFrame(data, index=s_ids + c_ids)

    res = compute_group_statistics(
        mat, s_ids, c_ids, min_samples_sarcoma=5, min_samples_control=20
    )
    # G_NAN must be excluded before FDR
    assert "G_NAN" not in set(res["feature"])
    assert len(res) == 3

    row_sig = res[res["feature"] == "G_SIG"].iloc[0]
    x = mat.loc[s_ids, "G_SIG"].dropna().to_numpy()
    y = mat.loc[c_ids, "G_SIG"].dropna().to_numpy()
    t_ref, p_ref = stats.ttest_ind(x, y, equal_var=False)
    _, mwu_ref = stats.mannwhitneyu(x, y, alternative="two-sided")

    assert np.isclose(row_sig["t_stat"], t_ref, rtol=1e-10)
    assert np.isclose(row_sig["p_value"], p_ref, rtol=1e-10)
    assert np.isclose(row_sig["mwu_p"], mwu_ref, rtol=1e-10)
    assert row_sig["mean_diff"] < 0.0
    assert row_sig["n_sarcoma"] == 7
    assert row_sig["n_control"] == 29

    # Zero-variance constant column must be finite/safe (no division by zero)
    row_const = res[res["feature"] == "G_CONST"].iloc[0]
    assert np.isnan(row_const["cohens_d"])
    assert row_const["t_stat"] == 0.0
    assert row_const["p_value"] == 1.0


def test_common_essentials_excluded_before_fdr_and_priority_flags() -> None:
    rng = np.random.default_rng(7)
    s_ids = [f"S{i}" for i in range(6)]
    c_ids = [f"C{i}" for i in range(25)]
    n = len(s_ids) + len(c_ids)
    is_s = np.array([True] * 6 + [False] * 25)
    mat = pd.DataFrame(
        {
            "RPL5 (6125)": rng.normal(-1.8, 0.1, n),
            "CDK4 (1019)": np.where(is_s, rng.normal(-1.0, 0.05, n), rng.normal(-0.05, 0.05, n)),
            "OUTLIER (9999)": np.concatenate([[-2.5, -0.1, -0.1, -0.1, -0.1, -0.1], np.zeros(25)]),
        },
        index=s_ids + c_ids,
    )
    cfg = build_test_config()
    df, meta = analyze_targets_for_subtype(mat, s_ids, c_ids, {"RPL5"}, cfg)

    assert meta["n_common_essentials_excluded"] == 1
    assert "RPL5" not in set(df["gene_symbol"])
    cdk4 = df[df["gene_symbol"] == "CDK4"].iloc[0]
    assert bool(cdk4["is_priority_target"]) is True
    assert cdk4["n_dependent"] == 6
    assert np.isclose(cdk4["fraction_dependent"], 1.0)

    # Only 1 dependent line -> blocked by min_dependent_lines=2
    outlier = df[df["gene_symbol"] == "OUTLIER"].iloc[0]
    assert bool(outlier["is_priority_target"]) is False
    assert outlier["n_dependent"] == 1


def test_zero_hits_and_constant_different_means() -> None:
    s_ids = [f"S{i}" for i in range(5)]
    c_ids = [f"C{i}" for i in range(20)]
    mat = pd.DataFrame(
        {
            "G1 (1)": [0.0] * 25,
            "G_SEP (2)": [-1.0] * 5 + [0.0] * 20,
        },
        index=s_ids + c_ids,
    )
    res = compute_group_statistics(mat, s_ids, c_ids, min_samples_sarcoma=5, min_samples_control=20)
    sep_row = res[res["feature"] == "G_SEP (2)"].iloc[0]
    assert sep_row["p_value"] == 0.0
    assert sep_row["fdr"] == 0.0
    assert np.isinf(sep_row["t_stat"]) and sep_row["t_stat"] < 0


def test_negative_direction_ranked_above_strong_positive_genes() -> None:
    rng = np.random.default_rng(99)
    s_ids = [f"S{i}" for i in range(8)]
    c_ids = [f"C{i}" for i in range(25)]
    n = len(s_ids) + len(c_ids)
    is_s = np.array([True] * 8 + [False] * 25)
    mat = pd.DataFrame(
        {
            # Very strong positive gene (non-essential in sarcoma, essential in control)
            "KLF5 (688)": np.where(is_s, rng.normal(0.0, 0.02, n), rng.normal(-0.8, 0.02, n)),
            # Negative gene (sarcoma-vulnerable, not meeting sarcoma_mean < -0.5)
            "GLRX3 (10539)": np.where(is_s, rng.normal(-0.42, 0.05, n), rng.normal(-0.15, 0.05, n)),
        },
        index=s_ids + c_ids,
    )
    cfg = build_test_config()
    df, _ = analyze_targets_for_subtype(mat, s_ids, c_ids, set(), cfg)
    assert df.iloc[0]["gene_symbol"] == "GLRX3"
    assert df.iloc[0]["mean_diff"] < 0.0
    assert df.iloc[1]["gene_symbol"] == "KLF5"
    assert df.iloc[1]["mean_diff"] > 0.0
