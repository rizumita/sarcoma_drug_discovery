"""End-to-end mock pipeline integration tests (Steps 2-5)."""

from __future__ import annotations

import json

import pandas as pd

from sarcoma_drug_discovery.cli import run_pipeline


def test_e2e_mock_pipeline_full_outputs(mock_workspace) -> None:
    root, cfg, _ = mock_workspace
    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "report"))

    results = root / "results"
    assert (results / "target_genes_pan_sarcoma.csv").exists()
    assert (results / "target_genes_ewing_sarcoma.csv").exists()
    assert (results / "target_genes_osteosarcoma.csv").exists()
    # Osteosarcoma passed CRISPR (n=5) but failed PRISM (n=3)
    assert not (results / "drug_candidates_all_osteosarcoma.csv").exists()

    app_df = pd.read_csv(results / "drug_candidates_approved_pan_sarcoma.csv")
    assert not app_df.empty
    # Palbociclib matches priority target CDK4 with inhibitor MoA -> Tier 1
    palbo = app_df[app_df["drug_name"] == "palbociclib"].iloc[0]
    assert palbo["tier"] == "Tier 1"
    assert palbo["matched_targets"] == "CDK4"
    assert int(palbo["n_targets"]) == 2
    assert palbo["clinical_repurposing_status"] == "jp_approved_offlabel"

    # Doxorubicin -> Tier 2a, known sarcoma standard
    doxo = app_df[app_df["drug_name"].str.contains("doxorubicin")].iloc[0]
    assert doxo["tier"] == "Tier 2a"
    assert doxo["clinical_repurposing_status"] == "known_sarcoma_standard"

    # Agonist drug must NOT be Tier 1
    agon = app_df[app_df["drug_name"] == "fakeagonist"].iloc[0]
    assert agon["tier"] == "Tier 2b"

    # Topical drug flagged
    topical = app_df[app_df["drug_name"] == "chlorhexidine"].iloc[0]
    assert bool(topical["is_topical_or_non_systemic"]) is True

    # Withdrawn and pan-toxic drugs must NOT appear in approved CSV
    assert "oldtoxicdrug" not in set(app_df["drug_name"])
    assert "genericpoison" not in set(app_df["drug_name"])

    # Transparency columns exist in all drug CSV
    all_df = pd.read_csv(results / "drug_candidates_all_pan_sarcoma.csv")
    for col in (
        "p_value",
        "mwu_p",
        "fdr",
        "mwu_fdr",
        "mean_diff",
        "median_diff",
        "cohens_d",
        "sarcoma_mean",
        "control_mean",
        "sarcoma_median",
        "control_median",
        "n_sarcoma",
        "n_control",
        "approval_source",
        "clinical_repurposing_status",
    ):
        assert col in all_df.columns

    # Plots, report, metadata
    for expected in (
        "volcano_targets_pan_sarcoma.png",
        "volcano_drugs_pan_sarcoma.png",
        "heatmap_targets.png",
        "heatmap_drugs.png",
        "report.md",
        "run_metadata.json",
    ):
        p = results / expected
        assert p.exists() and p.stat().st_size > 0

    report_text = (results / "report.md").read_text(encoding="utf-8")
    assert "## 1. エグゼクティブサマリー" in report_text
    assert "## 2. ポジティブコントロール妥当性確認" in report_text
    assert "## 6. 解析の限界（Limitations）" in report_text
    assert "## 7. データソース・ライセンス・引用情報" in report_text

    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert "config_snapshot" in meta
    assert "input_hashes" in meta
    assert "versions" in meta
    assert meta["exclusion_summary"]["common_essentials_count"] == 2


def test_e2e_zero_significant_hits_is_safe(zero_hit_workspace) -> None:
    root, cfg, _ = zero_hit_workspace
    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "report"))

    results = root / "results"
    app_df = pd.read_csv(results / "drug_candidates_approved_pan_sarcoma.csv")
    assert app_df.empty
    assert "tier" in app_df.columns

    report_text = (results / "report.md").read_text(encoding="utf-8")
    assert "**0 件**" in report_text
    assert (results / "volcano_drugs_pan_sarcoma.png").exists()
    assert (results / "heatmap_drugs.png").exists()
    assert (results / "heatmap_targets.png").exists()
    assert (results / "run_metadata.json").exists()


def test_e2e_separate_step_runs_populate_audits_and_common_essential_reason(mock_workspace) -> None:
    root, cfg, _ = mock_workspace
    # Run each step separately to verify audit JSON persistence across invocations.
    run_pipeline(cfg, root, steps=("preprocess",))
    run_pipeline(cfg, root, steps=("targets",))
    run_pipeline(cfg, root, steps=("drugs",))
    run_pipeline(cfg, root, steps=("report",))

    results = root / "results"
    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert "pan_sarcoma" in meta["exclusion_summary"]["target_audit"]
    assert "pan_sarcoma" in meta["exclusion_summary"]["drug_audit"]
    assert meta["exclusion_summary"]["target_audit"]["pan_sarcoma"]["n_common_essentials_excluded"] == 2

    # Inject RPL5 into known_drivers check isn't needed; confirm report section 3 has no positive mean_diff.
    report_text = (results / "report.md").read_text(encoding="utf-8")
    sec3 = report_text.split("## 3. 肉腫特異的標的遺伝子", 1)[1].split("## 4.", 1)[0]
    assert "CDK4" in sec3
    assert "MDM2" in sec3
    assert "KLF5" not in sec3


def test_e2e_with_secondary_step_updates_csv_and_report(mock_workspace) -> None:
    root, cfg, info = mock_workspace
    # Add a compact Secondary Screen CSV covering palbociclib across Ewing & control models.
    sec_rows = []
    for mid in info["ewing_ids"]:
        sec_rows.append(
            {
                "broad_id": "BRD-CDK4INH",
                "depmap_id": mid,
                "screen_id": "MTS010",
                "lower_limit": 0.05,
                "r2": 0.85,
                "auc": 0.32,
                "ic50": 0.15,
                "name": "palbociclib",
                "passed_str_profiling": True,
            }
        )
    for mid in info["ctrl_ids"][:15]:
        sec_rows.append(
            {
                "broad_id": "BRD-CDK4INH",
                "depmap_id": mid,
                "screen_id": "HTS002",
                "lower_limit": 0.8,
                "r2": 0.4,
                "auc": 0.88,
                "ic50": 9.5,
                "name": "palbociclib",
                "passed_str_profiling": True,
            }
        )
    sec_path = root / "data" / "raw" / "secondary.csv"
    pd.DataFrame(sec_rows).to_csv(sec_path, index=False)
    cfg.data.files.prism_secondary.filename = "secondary.csv"

    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "secondary", "report"))

    app_df = pd.read_csv(root / "results" / "drug_candidates_approved_pan_sarcoma.csv")
    assert "sec_validated" in app_df.columns
    assert "sec_sarcoma_median_r2" in app_df.columns
    assert "sec_screens_used" in app_df.columns
    palbo = app_df[app_df["drug_name"] == "palbociclib"].iloc[0]
    assert bool(palbo["sec_validated"]) is True

    report_text = (root / "results" / "report.md").read_text(encoding="utf-8")
    assert "PRISM Secondary Screen（8点用量反応曲線 AUC / IC50）検証サマリー" in report_text
    assert "Primary 承認済み候補の Secondary 用量反応詳細" in report_text
    assert "Secondary 用量反応検証" in report_text

    meta = json.loads((root / "results" / "run_metadata.json").read_text(encoding="utf-8"))
    assert "prism_secondary" in meta["input_hashes"]
    assert meta["secondary_audit"]["filename"] == "secondary.csv"
