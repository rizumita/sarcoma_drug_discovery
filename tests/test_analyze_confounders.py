"""Unit tests for Step 4f confounder-adjusted sensitivity analysis (HC3 OLS)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from sarcoma_drug_discovery.analyze_confounders import (
    build_model_covariates,
    compute_confounder_stats_for_matrix,
    compute_proliferation_score,
    enrich_results_with_confounders,
    fit_ols_hc3_batch,
)
from tests.conftest import build_test_config


def test_fit_ols_hc3_batch_matches_statsmodels_exact() -> None:
    rng = np.random.default_rng(42)
    n = 60
    x_treat = np.array([1.0] * 18 + [0.0] * 42)
    z1 = rng.normal(0.0, 1.0, n)
    z2 = (rng.uniform(0.0, 1.0, n) > 0.7).astype(float)
    Z_cov = np.column_stack([np.ones(n), z1, z2])

    # Heteroscedastic errors to thoroughly exercise HC3 sandwich variance.
    sigma = np.where(x_treat == 1.0, 1.4, 0.5)
    y1 = -1.2 * x_treat + 0.8 * z1 - 0.3 * z2 + rng.normal(0.0, sigma)
    y2 = 0.0 * x_treat + 1.5 * z1 + 0.5 * z2 + rng.normal(0.0, sigma)
    y3 = -0.6 * x_treat - 0.4 * z1 + 0.2 * z2 + rng.normal(0.0, sigma)
    Y = np.column_stack([y1, y2, y3])

    betas, ses, ps = fit_ols_hc3_batch(Y, x_treat, Z_cov)
    X_sm = np.column_stack([x_treat, Z_cov])
    for j in range(3):
        res = sm.OLS(Y[:, j], X_sm).fit(cov_type="HC3", use_t=True)
        assert betas[j] == pytest.approx(float(res.params[0]), abs=1e-8)
        assert ses[j] == pytest.approx(float(res.bse[0]), abs=1e-8)
        assert ps[j] == pytest.approx(float(res.pvalues[0]), abs=1e-8)


def test_confounder_analysis_separates_robust_ageshared_and_prolif_confounded() -> None:
    cfg = build_test_config()
    cfg.statistics.confounders.min_samples_sarcoma = 10
    cfg.statistics.confounders.min_samples_control = 20
    cfg.statistics.confounders.min_adherent_sarcoma = 5
    rng = np.random.default_rng(1)

    sarc_ids = [f"S{i:02d}" for i in range(1, 21)]
    ctrl_ids = [f"C{i:02d}" for i in range(1, 51)]
    all_ids = sarc_ids + ctrl_ids

    # Sarcoma is enriched for Pediatric & slightly higher proliferation.
    age = ["Pediatric"] * 18 + ["Adult"] * 2 + ["Pediatric"] * 2 + ["Adult"] * 48
    growth = ["Adherent"] * 16 + ["Suspension"] * 4 + ["Adherent"] * 45 + ["Suspension"] * 5
    sex = ["Male" if i % 2 == 0 else "Female" for i in range(len(all_ids))]
    prolif_vals = np.array(
        list(rng.normal(0.8, 0.3, 20)) + list(rng.normal(-0.2, 0.4, 50)), dtype=float
    )
    is_sarc = np.array([1.0] * 20 + [0.0] * 50)
    is_ped = np.array([1.0 if a == "Pediatric" else 0.0 for a in age])

    model_df = pd.DataFrame(
        {"ModelID": all_ids, "GrowthPattern": growth, "AgeCategory": age, "Sex": sex}
    )
    prolif_s = pd.Series(prolif_vals, index=all_ids, name="proliferation_score")
    cov_df = build_model_covariates(model_df, all_ids, prolif_s)

    mat = pd.DataFrame(
        {
            "ROBUST_HIT": -1.5 * is_sarc + rng.normal(0.0, 0.25, len(all_ids)),
            "PROLIF_ARTIFACT": -1.4 * prolif_vals + rng.normal(0.0, 0.35, len(all_ids)),
            "AGE_SHARED": -1.5 * is_ped + rng.normal(0.0, 0.25, len(all_ids)),
            "UNADJ_NOISE": rng.normal(0.0, 0.5, len(all_ids)),
            "POSITIVE_CTRL": 1.0 * is_sarc + rng.normal(0.0, 0.25, len(all_ids)),
        },
        index=all_ids,
    )

    stats_df = compute_confounder_stats_for_matrix(
        mat, sarc_ids, ctrl_ids, cov_df, cfg, use_proliferation=True
    )
    base_res = pd.DataFrame(
        [
            {"feature": "ROBUST_HIT", "mean_diff": -1.5, "p_value": 1e-8},
            {"feature": "PROLIF_ARTIFACT", "mean_diff": -1.4, "p_value": 1e-6},
            {"feature": "AGE_SHARED", "mean_diff": -1.5, "p_value": 1e-6},
            {"feature": "UNADJ_NOISE", "mean_diff": -0.05, "p_value": 0.70},
            {"feature": "POSITIVE_CTRL", "mean_diff": 1.0, "p_value": 1e-5},
        ]
    )
    out = enrich_results_with_confounders(base_res, stats_df, key_col="feature", config=cfg)
    by_f = {r["feature"]: r for _, r in out.iterrows()}

    assert by_f["ROBUST_HIT"]["confounder_status"] == "Robust (Full-Adj FDR)"
    assert by_f["PROLIF_ARTIFACT"]["confounder_status"] == "Confounded (Growth/Prolif)"
    assert by_f["AGE_SHARED"]["confounder_status"] == "Tech-Robust / Age-Shared"
    assert by_f["UNADJ_NOISE"]["confounder_status"] == "Not Significant (Unadjusted)"
    assert by_f["POSITIVE_CTRL"]["confounder_status"] == "Not Evaluated"

    # Also verify nominal-only full-adj hit gets separated from FDR hit.
    nom_stats = pd.DataFrame(
        [
            {
                "feature": "NOM_HIT",
                "adj_n_sarcoma": 20,
                "adj_n_control": 50,
                "tech_adj_beta": -0.6,
                "tech_adj_se": 0.15,
                "tech_adj_p": 0.001,
                "tech_adj_fdr": 0.02,
                "full_adj_beta": -0.4,
                "full_adj_se": 0.18,
                "full_adj_p": 0.02,
                "full_adj_fdr": 0.20,
                "adherent_n_sarcoma": 12,
                "adherent_mean_diff": -0.5,
                "adherent_p": 0.01,
            }
        ]
    )
    nom_out = enrich_results_with_confounders(
        pd.DataFrame([{"feature": "NOM_HIT", "mean_diff": -0.7, "p_value": 1e-4}]),
        nom_stats,
        key_col="feature",
        config=cfg,
    )
    assert nom_out.iloc[0]["confounder_status"] == "Robust (Full-Adj Nominal)"


def test_confounder_enrichment_is_idempotent_and_works_without_expression() -> None:
    cfg = build_test_config()
    cfg.statistics.confounders.min_samples_sarcoma = 5
    cfg.statistics.confounders.min_samples_control = 20
    rng = np.random.default_rng(7)
    sarc_ids = [f"S{i:02d}" for i in range(1, 11)]
    ctrl_ids = [f"C{i:02d}" for i in range(1, 31)]
    all_ids = sarc_ids + ctrl_ids

    # Expression absent -> proliferation score all NaN, still works with Model.csv covariates.
    prolif = compute_proliferation_score(pd.DataFrame(), all_ids, ["MKI67"])
    assert prolif.isna().all()
    model_df = pd.DataFrame(
        {
            "ModelID": all_ids,
            "GrowthPattern": ["Adherent"] * len(all_ids),
            "AgeCategory": ["Adult"] * len(all_ids),
        }
    )
    cov_df = build_model_covariates(model_df, all_ids, prolif)
    mat = pd.DataFrame(
        {"G1": np.where([m in sarc_ids for m in all_ids], -1.2, 0.0) + rng.normal(0.0, 0.1, len(all_ids))},
        index=all_ids,
    )
    stats_df = compute_confounder_stats_for_matrix(
        mat, sarc_ids, ctrl_ids, cov_df, cfg, use_proliferation=False
    )
    base_res = pd.DataFrame([{"feature": "G1", "mean_diff": -1.2}])
    out1 = enrich_results_with_confounders(base_res, stats_df, key_col="feature", config=cfg)
    out2 = enrich_results_with_confounders(out1, stats_df, key_col="feature", config=cfg)
    assert list(out1.columns) == list(out2.columns)
    assert out1.equals(out2)
    assert out1.iloc[0]["confounder_status"] == "Robust (Full-Adj FDR)"
