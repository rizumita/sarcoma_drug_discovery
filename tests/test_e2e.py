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


def test_e2e_with_biomarkers_step_updates_targets_csv_and_report(mock_workspace) -> None:
    root, cfg, info = mock_workspace
    raw_dir = root / "data" / "raw"
    all_models = info["ewing_ids"] + info["osteo_ids"] + info["lipo_ids"] + info["ctrl_ids"]
    sarc_models = info["ewing_ids"] + info["osteo_ids"] + info["lipo_ids"]
    n_all = len(all_models)

    rng = __import__("numpy").random.default_rng(99)
    # Expression matrix with DepMap empty first header column & SYMBOL (ENTREZ) format
    slfn11_vals = [
        float(5.5 - 0.4 * idx) if m in sarc_models else 1.5
        for idx, m in enumerate(all_models)
    ]
    expr_df = __import__("pandas").DataFrame(
        {
            "CDK4 (1019)": [4.8 if m in sarc_models else 2.5 for m in all_models],
            "MDM2 (4193)": [0.1 if m in sarc_models else 2.0 for m in all_models],  # low/unexpressed!
            "FLI1 (2313)": [5.2 if m in info["ewing_ids"] else 0.5 for m in all_models],
            "SLFN11 (91607)": slfn11_vals,
        },
        index=all_models,
    )
    expr_df.index.name = ""
    expr_df.to_csv(raw_dir / "expr.csv")

    dam_df = __import__("pandas").DataFrame(
        {
            "TP53 (7157)": [1 if i < 6 else 0 for i in range(len(sarc_models))] + [0] * len(info["ctrl_ids"]),
            "ATRX (546)": [1 if i < 4 else 0 for i in range(len(sarc_models))] + [0] * len(info["ctrl_ids"]),
        },
        index=all_models,
    )
    dam_df.index.name = ""
    dam_df.to_csv(raw_dir / "mut_dam.csv")

    hot_df = __import__("pandas").DataFrame(
        {
            "TP53 (7157)": [0] * n_all,
        },
        index=all_models,
    )
    hot_df.index.name = ""
    hot_df.to_csv(raw_dir / "mut_hot.csv")

    cn_df = __import__("pandas").DataFrame(
        {
            "TP53 (7157)": [2.0] * n_all,
            "MDM2 (4193)": [8.0 if i < 5 else 2.0 for i in range(len(sarc_models))] + [2.0] * len(info["ctrl_ids"]),
        },
        index=all_models,
    )
    cn_df.index.name = ""
    cn_df.to_csv(raw_dir / "abs_cn.csv")

    cfg.data.files.omics_expression.filename = "expr.csv"
    cfg.data.files.omics_mutations_damaging.filename = "mut_dam.csv"
    cfg.data.files.omics_mutations_hotspot.filename = "mut_hot.csv"
    cfg.data.files.omics_cn.filename = "abs_cn.csv"
    cfg.statistics.biomarkers.min_group_size = 4
    cfg.statistics.biomarkers.min_corr_samples = 8

    # Make palbociclib track SLFN11 strongly in sarcoma models to assert non-empty output
    p_mat_path = raw_dir / "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv"
    p_mat = pd.read_csv(p_mat_path, index_col=0)
    for idx, m in enumerate(sarc_models):
        if m in p_mat.columns:
            p_mat.loc["BRD-CDK4INH::batch1", m] = -2.0 + 0.1 * idx + float(rng.normal(0.0, 0.02))
            p_mat.loc["BRD-CDK4INH::batch2", m] = -2.0 + 0.1 * idx + float(rng.normal(0.0, 0.02))
    p_mat.to_csv(p_mat_path)

    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "biomarkers", "report"))

    t_pan = pd.read_csv(root / "results" / "target_genes_pan_sarcoma.csv")
    assert "expr_validation_status" in t_pan.columns
    assert "is_validated_priority_target" in t_pan.columns
    cdk4 = t_pan[t_pan["gene_symbol"] == "CDK4"].iloc[0]
    mdm2 = t_pan[t_pan["gene_symbol"] == "MDM2"].iloc[0]
    assert cdk4["expr_validation_status"] == "expressed"
    assert bool(cdk4["is_validated_priority_target"]) is True
    assert mdm2["expr_validation_status"] == "low_or_unexpressed"
    assert bool(mdm2["is_validated_priority_target"]) is False

    assert (root / "results" / "biomarker_expression_drug_correlations.csv").exists()
    assert (root / "results" / "biomarker_genetic_drug_stratification.csv").exists()
    assert (root / "results" / "biomarker_summary.png").exists()

    report_text = (root / "results" / "report.md").read_text(encoding="utf-8")
    assert "DepMap 発現検証・バイオマーカー層別化サマリー" in report_text
    assert "CRISPR 優先標的の mRNA 発現検証" in report_text
    assert "発現検証" in report_text

    meta = json.loads((root / "results" / "run_metadata.json").read_text(encoding="utf-8"))
    assert "omics_expression" in meta["input_hashes"]
    # In pan_sarcoma, MDM2 (0.1) and FLI1 (0.5 in 7/13 non-Ewing lines) are low/unexpressed.
    pan_val = meta["biomarker_audit"]["target_expression_validation"]["pan_sarcoma"]
    assert pan_val["n_priority_low_or_unexpressed"] == 2
    assert set(pan_val["low_or_unexpressed_priority_genes"]) == {"FLI1", "MDM2"}
    # In ewing_sarcoma, FLI1 (5.2) is expressed while MDM2 (0.1) is low/unexpressed.
    t_ew = pd.read_csv(root / "results" / "target_genes_ewing_sarcoma.csv")
    fli1_ew = t_ew[t_ew["gene_symbol"] == "FLI1"].iloc[0]
    assert fli1_ew["expr_validation_status"] == "expressed"
    assert bool(fli1_ew["is_validated_priority_target"]) is True


def test_e2e_with_pk_step_updates_csv_plot_and_report(mock_workspace) -> None:
    root, cfg, info = mock_workspace
    sec_rows = []
    for mid in info["ewing_ids"]:
        sec_rows.append(
            {
                "broad_id": "BRD-CDK4INH",
                "depmap_id": mid,
                "screen_id": "MTS010",
                "lower_limit": 0.05,
                "r2": 0.85,
                "auc": 0.30,
                "ic50": 0.12,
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
                "lower_limit": 0.85,
                "r2": 0.4,
                "auc": 0.90,
                "ic50": 9.8,
                "name": "palbociclib",
                "passed_str_profiling": True,
            }
        )
    pd.DataFrame(sec_rows).to_csv(root / "data" / "raw" / "secondary.csv", index=False)
    cfg.data.files.prism_secondary.filename = "secondary.csv"

    ref_dir = root / "data" / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "drug_name": "palbociclib",
                "synonyms": "",
                "dose_regimen": "125 mg QD",
                "route": "PO",
                "total_cmax_uM": 0.101,
                "ppb_raw": "85%",
                "fu_est": 0.15,
                "is_fu_upper_bound": False,
                "unbound_cmax_uM": 0.01515,
                "source": "PMC5511563",
                "notes": "",
            }
        ]
    ).to_csv(ref_dir / "clinical_pk_cmax.csv", index=False)
    cfg.pk.reference_csv = "data/reference/clinical_pk_cmax.csv"

    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "secondary", "pk", "report"))

    app_df = pd.read_csv(root / "results" / "drug_candidates_approved_pan_sarcoma.csv")
    assert "pk_feasibility_tier" in app_df.columns
    palbo = app_df[app_df["drug_name"] == "palbociclib"].iloc[0]
    assert palbo["pk_feasibility_tier"] == "Unlikely (<0.25x)"

    assert (root / "results" / "pk_feasibility_scatter.png").exists()
    report_text = (root / "results" / "report.md").read_text(encoding="utf-8")
    assert "臨床到達濃度（unbound Cmax）& PK 実現性評価サマリー" in report_text
    assert "PK実現性" in report_text

    meta = json.loads((root / "results" / "run_metadata.json").read_text(encoding="utf-8"))
    assert "pk_reference_csv" in meta["input_hashes"]
    assert meta["pk_audit"]["reference_csv"] == "data/reference/clinical_pk_cmax.csv"


def test_e2e_with_confounders_step_updates_csv_and_report(mock_workspace) -> None:
    root, cfg, info = mock_workspace
    model_path = root / "data" / "raw" / "Model.csv"
    m_df = pd.read_csv(model_path)
    sarc_set = set(info["ewing_ids"] + info["osteo_ids"] + info["lipo_ids"])
    m_df["GrowthPattern"] = ["Adherent" if i % 5 != 0 else "Suspension" for i in range(len(m_df))]
    m_df["AgeCategory"] = ["Pediatric" if (m in sarc_set and i % 3 != 0) else "Adult" for i, m in enumerate(m_df["ModelID"])]
    m_df["Sex"] = ["Male" if i % 2 == 0 else "Female" for i in range(len(m_df))]
    m_df.to_csv(model_path, index=False)

    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "confounders", "report"))

    t_pan = pd.read_csv(root / "results" / "target_genes_pan_sarcoma.csv", low_memory=False)
    assert "confounder_status" in t_pan.columns
    assert "tech_adj_p" in t_pan.columns
    assert "full_adj_p" in t_pan.columns
    cdk4 = t_pan[t_pan["gene_symbol"] == "CDK4"].iloc[0]
    assert cdk4["confounder_status"] == "Robust (Full-Adj FDR)"

    app_df = pd.read_csv(root / "results" / "drug_candidates_approved_pan_sarcoma.csv", low_memory=False)
    assert "confounder_status" in app_df.columns
    palbo = app_df[app_df["drug_name"] == "palbociclib"].iloc[0]
    assert palbo["confounder_status"] == "Robust (Full-Adj FDR)"

    report_text = (root / "results" / "report.md").read_text(encoding="utf-8")
    assert "交絡因子調整・感度分析サマリー（HC3 ロバスト OLS）" in report_text
    assert "共変量バランス" in report_text
    assert "Primary 承認薬・CRISPR 優先標的の交絡耐性" in report_text

    meta = json.loads((root / "results" / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["confounder_audit"]["enabled"] is True


def test_e2e_with_fusions_and_pathways_updates_outputs_and_report(mock_workspace) -> None:
    root, cfg, info = mock_workspace
    raw_dir = root / "data" / "raw"
    fus_rows = [
        {"ModelID": mid, "FusionName": "EWSR1--FLI1", "LeftGene": "EWSR1 (ENSG1)", "RightGene": "FLI1 (ENSG2)", "FFPM": 2.0}
        for mid in info["ewing_ids"]
    ]
    pd.DataFrame(fus_rows).to_csv(raw_dir / "OmicsFusionFiltered.csv", index=False)
    cfg.data.files.omics_fusion.filename = "OmicsFusionFiltered.csv"

    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "fusions", "pathways", "report"))

    assert (root / "results" / "fusion_cell_line_catalog.csv").exists()
    assert (root / "results" / "fusion_rms_crispr_comparison.csv").exists()
    assert (root / "results" / "fusion_rms_prism_comparison.csv").exists()
    assert (root / "results" / "fusion_rms_stratification.png").exists()
    assert (root / "results" / "pathway_enrichment_crispr.csv").exists()
    assert (root / "results" / "pathway_selenocysteine_genes.csv").exists()
    assert (root / "results" / "pathway_redox_drugs.csv").exists()
    assert (root / "results" / "pathway_seleno_drug_correlations.csv").exists()
    assert (root / "results" / "pathway_selenocysteine_heatmap.png").exists()

    cat_df = pd.read_csv(root / "results" / "fusion_cell_line_catalog.csv")
    ew_cat = cat_df[cat_df["ModelID"].isin(info["ewing_ids"])]
    assert (ew_cat["primary_fusion_class"] == "EWSR1/FUS::ETS").all()

    report_text = (root / "results" / "report.md").read_text(encoding="utf-8")
    assert "融合遺伝子カタログ・妥当性検証" in report_text
    assert "経路エンリッチメント & セレノシステイン / GPX4 / レドックス軸深掘り" in report_text

    meta = json.loads((root / "results" / "run_metadata.json").read_text(encoding="utf-8"))
    assert "omics_fusion" in meta["input_hashes"]
    assert meta["fusion_audit"]["enabled"] is True
    assert meta["pathway_audit"]["enabled"] is True


def test_e2e_with_dossiers_step_generates_cards_and_report_links(mock_workspace) -> None:
    root, cfg, _ = mock_workspace
    run_pipeline(cfg, root, steps=("preprocess", "targets", "drugs", "dossiers", "report"))

    audit_path = root / "data" / "processed" / "dossier_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["n_dossiers"] >= 1
    assert (root / "results" / "dossiers" / "index.md").exists()

    first = audit["dossiers"][0]
    assert (root / "results" / "dossiers" / first["md_file"]).exists()
    assert (root / "results" / "dossiers" / first["png_file"]).exists()

    report_text = (root / "results" / "report.md").read_text(encoding="utf-8")
    assert "臨床1ページ薬剤ドシエ" in report_text
    assert f"dossiers/{first['md_file']}" in report_text
    meta = json.loads((root / "results" / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["dossier_audit"]["n_dossiers"] == audit["n_dossiers"]


def test_e2e_with_sensitivity_step_generates_csvs_and_report_section(mock_workspace) -> None:
    root, cfg, _ = mock_workspace
    run_pipeline(
        cfg,
        root,
        steps=("preprocess", "targets", "drugs", "confounders", "dossiers", "sensitivity", "report"),
    )

    results = root / "results"
    for fname in (
        "sensitivity_primary_secondary_overlap.csv",
        "sensitivity_slfn11_stratified.csv",
        "sensitivity_gpx4_ewing_excluded.csv",
        "sensitivity_osteosarcoma_qc_excluded.csv",
    ):
        p = results / fname
        assert p.exists() and p.stat().st_size > 0

    audit_path = root / "data" / "processed" / "sensitivity_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["enabled"] is True

    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["sensitivity_audit"]["enabled"] is True


def test_e2e_with_external_validation_mock_csvs(mock_workspace) -> None:
    root, cfg, info = mock_workspace
    raw_dir = root / "data" / "raw"
    # Build mock CTRP v2 & GDSC2 CSVs covering sarcoma + control models
    all_ids = info["ewing_ids"] + info["osteo_ids"] + info["ctrl_ids"]
    m_df = pd.read_csv(raw_dir / "Model.csv").set_index("ModelID")
    name_col = (
        "StrippedCellLineName"
        if "StrippedCellLineName" in m_df.columns
        else ("CellLineName" if "CellLineName" in m_df.columns else None)
    )
    if name_col is None:
        m_df["StrippedCellLineName"] = m_df.index.astype(str)
        m_df.reset_index().to_csv(raw_dir / "Model.csv", index=False)
        name_col = "StrippedCellLineName"

    ctrp_rows = []
    gdsc_rows = []
    for mid in all_ids:
        cname = str(m_df.loc[mid, name_col])
        is_sarc = mid not in set(info["ctrl_ids"])
        ctrp_rows.append({"cell_line": cname, "drug_name": "1S,3R-RSL-3", "aac": 0.78 if is_sarc else 0.25})
        gdsc_rows.append({"CELL_LINE_NAME": cname, "DRUG_NAME": "Talazoparib", "AUC": 0.30 if is_sarc else 0.85, "LN_IC50": -2.0 if is_sarc else 1.5})

    pd.DataFrame(ctrp_rows).to_csv(raw_dir / "mock_ctrp.csv", index=False)
    pd.DataFrame(gdsc_rows).to_csv(raw_dir / "mock_gdsc2.csv", index=False)
    cfg.data.files.ctrp_v2.filename = "mock_ctrp.csv"
    cfg.data.files.gdsc2.filename = "mock_gdsc2.csv"
    cfg.data.files.gdsc1.filename = None

    run_pipeline(
        cfg,
        root,
        steps=("preprocess", "targets", "drugs", "confounders", "sensitivity", "external_val", "report"),
    )

    results = root / "results"
    for fname in (
        "external_ctrp_gpx4_validation.csv",
        "external_gdsc_drug_validation.csv",
        "external_cell_line_overlap.csv",
        "external_validation_summary.png",
    ):
        p = results / fname
        assert p.exists() and p.stat().st_size > 0

    ctrp_out = pd.read_csv(results / "external_ctrp_gpx4_validation.csv")
    rsl = ctrp_out[(ctrp_out["cohort"] == "pan_sarcoma") & (ctrp_out["drug_name"] == "RSL3")].iloc[0]
    assert rsl["status"] == "evaluated"
    assert float(rsl["mean_diff_auc"]) < -0.3

    report_text = (results / "report.md").read_text(encoding="utf-8")
    assert "独立外部検証サマリー（Phase 3A" in report_text
    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["external_val_audit"]["enabled"] is True


def test_e2e_with_patient_cohort_mock_tarball(mock_workspace) -> None:
    import io
    import tarfile

    import numpy as np

    from sarcoma_drug_discovery.analyze_patient_cohort import get_patient_cohort_required_genes

    root, cfg, _ = mock_workspace
    raw_dir = root / "data" / "raw"
    rng = np.random.default_rng(123)
    genes = get_patient_cohort_required_genes(cfg)
    pat_rows, smp_rows = [], []
    expr_cols: dict[str, list[float]] = {}
    for i in range(40):
        pid = f"TCGA-E2-{i:04d}"
        sid = f"{pid}-01"
        ctd, onco = ("Leiomyosarcoma", "LMS") if i < 20 else ("Dedifferentiated Liposarcoma", "DDLS")
        t_os = float(np.clip(rng.exponential(30.0), 1.0, 120.0))
        ev_os = int(rng.binomial(1, 0.7))
        pat_rows.append(
            {
                "PATIENT_ID": pid,
                "AGE": int(rng.integers(40, 75)),
                "SEX": "Male" if i % 2 == 0 else "Female",
                "OS_MONTHS": round(t_os, 2),
                "OS_STATUS": "1:DECEASED" if ev_os else "0:LIVING",
                "PFS_MONTHS": round(max(0.5, t_os * 0.7), 2),
                "PFS_STATUS": "1:PROGRESSION" if ev_os else "0:CENSORED",
                "SUBTYPE": f"SARC_{onco}",
            }
        )
        smp_rows.append(
            {
                "PATIENT_ID": pid,
                "SAMPLE_ID": sid,
                "SAMPLE_TYPE": "Primary",
                "CANCER_TYPE_DETAILED": ctd,
                "ONCOTREE_CODE": onco,
            }
        )
        expr_cols[sid] = [float(max(1.0, rng.normal(250.0, 60.0))) for _ in genes]

    expr_df = pd.DataFrame(expr_cols)
    expr_df.insert(0, "Entrez_Gene_Id", np.arange(1, len(genes) + 1))
    expr_df.insert(0, "Hugo_Symbol", genes)

    tb_path = raw_dir / "mock_tcga_sarc.tar.gz"
    with tarfile.open(tb_path, "w:gz") as tf:
        for arcname, df_obj in (
            ("sarc/data_clinical_patient.txt", pd.DataFrame(pat_rows)),
            ("sarc/data_clinical_sample.txt", pd.DataFrame(smp_rows)),
            ("sarc/data_mrna_seq_v2_rsem.txt", expr_df),
        ):
            payload = df_obj.to_csv(sep="\t", index=False).encode("utf-8")
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    cfg.data.files.tcga_sarc_tarball.filename = "mock_tcga_sarc.tar.gz"
    run_pipeline(cfg, root, steps=("preprocess", "patient_cohort", "report"))

    results = root / "results"
    for fname in (
        "patient_tcga_sarc_pathway_scores.csv",
        "patient_tcga_sarc_survival.csv",
        "patient_tcga_sarc_tme_correlations.csv",
        "patient_tcga_sarc_summary.png",
    ):
        p = results / fname
        assert p.exists() and p.stat().st_size > 0

    report_text = (results / "report.md").read_text(encoding="utf-8")
    assert "実患者コホート照合サマリー（Phase 3B" in report_text
    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["patient_cohort_audit"]["source_present"] is True
    assert "tcga_sarc_tarball" in meta["input_hashes"]


def test_e2e_with_sl_resistance_and_pediatric_cohort_mock_tarball(mock_workspace) -> None:
    import io
    import tarfile

    import numpy as np

    from sarcoma_drug_discovery.analyze_patient_cohort import get_patient_cohort_required_genes

    root, cfg, _ = mock_workspace
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    rng = np.random.default_rng(456)

    # Create mock omics matrices so sl_resistance exercises genetic SL + expression markers.
    model_df = pd.read_csv(raw_dir / cfg.data.files.model.filename)
    model_ids = model_df["ModelID"].astype(str).tolist()
    n_m = len(model_ids)
    alt_genes = ["TP53", "RB1", "CDKN2A", "ATRX", "MDM2", "CDK4", "MYC"]
    expr_genes = [
        "SLFN11", "MGMT", "ABCB1", "ABCG2", "SLC7A11", "GPX4", "ZEB1", "BCL2L1", "MCL1",
        "MDM2", "CDK4", "RB1", "TP53",
    ]
    mut_df = pd.DataFrame(0, index=model_ids, columns=alt_genes)
    mut_df.iloc[:6, mut_df.columns.get_loc("TP53")] = 1
    mut_df.iloc[2:8, mut_df.columns.get_loc("RB1")] = 1
    mut_df.index.name = "ModelID"
    mut_df.to_csv(raw_dir / "mock_mut_damaging.csv")
    mut_df.to_csv(raw_dir / "mock_mut_hotspot.csv")
    cn_df = pd.DataFrame(2.0, index=model_ids, columns=alt_genes)
    cn_df.iloc[:5, cn_df.columns.get_loc("MDM2")] = 8.0
    cn_df.iloc[:5, cn_df.columns.get_loc("CDK4")] = 8.0
    cn_df.index.name = "ModelID"
    cn_df.to_csv(raw_dir / "mock_cn.csv")
    expr_mock = pd.DataFrame(rng.normal(4.0, 1.0, size=(n_m, len(expr_genes))), index=model_ids, columns=expr_genes)
    expr_mock.index.name = "ModelID"
    expr_mock.to_csv(raw_dir / "mock_expr.csv")
    cfg.data.files.omics_mutations_damaging.filename = "mock_mut_damaging.csv"
    cfg.data.files.omics_mutations_hotspot.filename = "mock_mut_hotspot.csv"
    cfg.data.files.omics_cn.filename = "mock_cn.csv"
    cfg.data.files.omics_expression.filename = "mock_expr.csv"
    cfg.statistics.sl_resistance.min_group_size = 2
    cfg.statistics.sl_resistance.min_corr_samples = 4

    # Create mock TARGET-OS tarball with DAYS_TO_BIRTH (censoring-recovered pediatric ages) and OS.
    genes = get_patient_cohort_required_genes(cfg)
    pat_rows, smp_rows = [], []
    expr_cols: dict[str, list[float]] = {}
    for i in range(36):
        pid = f"TARGET-40-E2{i:04d}"
        sid = f"{pid}-01A"
        age_years = float(rng.uniform(8.0, 22.0))
        t_os = float(np.clip(rng.exponential(28.0), 2.0, 100.0))
        ev_os = int(rng.binomial(1, 0.45))
        pat_rows.append(
            {
                "PATIENT_ID": pid,
                "AGE": 18 if age_years < 18.0 else int(age_years),
                "DAYS_TO_BIRTH": -int(round(age_years * 365.25)),
                "SEX": "Male" if i % 2 == 0 else "Female",
                "OS_MONTHS": round(t_os, 2),
                "OS_STATUS": "1:DECEASED" if ev_os else "0:LIVING",
                "VITAL_STATUS": "Dead" if ev_os else "Alive",
            }
        )
        smp_rows.append(
            {
                "PATIENT_ID": pid,
                "SAMPLE_ID": sid,
                "SPECIMEN_TYPE": "Primary Tumor",
                "CANCER_TYPE_DETAILED": "Osteosarcoma",
                "ONCOTREE_CODE": "OS",
            }
        )
        expr_cols[sid] = [float(max(0.1, rng.lognormal(2.5, 0.8))) for _ in genes]

    expr_tb = pd.DataFrame(expr_cols)
    expr_tb.insert(0, "Entrez_Gene_Id", np.arange(1, len(genes) + 1))
    expr_tb.insert(0, "Hugo_Symbol", genes)
    meta_fetch = {
        "study_id": "os_target_gdc",
        "molecular_profile_id": "os_target_gdc_mrna_seq_tpm",
        "n_genes_requested": len(genes),
        "n_genes_resolved": len(genes),
        "unresolved_genes": [],
    }
    tb_path = raw_dir / "mock_os_target_gdc.tar.gz"
    with tarfile.open(tb_path, "w:gz") as tf:
        for arcname, payload in (
            ("os_target_gdc/data_clinical_patient.txt", pd.DataFrame(pat_rows).to_csv(sep="\t", index=False).encode("utf-8")),
            ("os_target_gdc/data_clinical_sample.txt", pd.DataFrame(smp_rows).to_csv(sep="\t", index=False).encode("utf-8")),
            ("os_target_gdc/data_mrna_seq_v2_rsem.txt", expr_tb.to_csv(sep="\t", index=False).encode("utf-8")),
            ("os_target_gdc/meta_fetch.json", json.dumps(meta_fetch).encode("utf-8")),
        ):
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    cfg.data.files.target_os_tarball.filename = "mock_os_target_gdc.tar.gz"
    cfg.statistics.pediatric_cohort.min_events_survival = 5
    cfg.statistics.pediatric_cohort.min_corr_samples = 10

    run_pipeline(cfg, root, steps=("preprocess", "sl_resistance", "pediatric_cohort", "report"))

    results = root / "results"
    for fname in (
        "sl_genetic_dependencies.csv",
        "resistance_crispr_combinations.csv",
        "resistance_expression_markers.csv",
        "sl_resistance_summary.png",
        "pediatric_target_os_pathway_summary.csv",
        "pediatric_target_os_survival.csv",
        "pediatric_target_os_tme_correlations.csv",
        "pediatric_target_os_summary.png",
    ):
        p = results / fname
        assert p.exists() and p.stat().st_size > 0

    assert (proc_dir / "sl_resistance_audit.json").exists()
    assert (proc_dir / "pediatric_cohort_audit.json").exists()

    report_text = (results / "report.md").read_text(encoding="utf-8")
    assert "合成致死・薬剤耐性メカニズム・併用標的候補サマリー" in report_text
    assert "小児・AYA 骨肉腫コホート照合サマリー" in report_text
    assert "TARGET GDC Osteosarcoma (`os_target_gdc`)" in report_text

    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["sl_resistance_audit"]["status"] == "completed"
    assert meta["pediatric_cohort_audit"]["source_present"] is True
    assert "target_os_tarball" in meta["input_hashes"]
    assert meta["generated_files"]["sl_resistance_summary"] == "sl_resistance_summary.png"
    assert meta["generated_files"]["pediatric_target_os_summary"] == "pediatric_target_os_summary.png"


def test_e2e_with_therapeutic_window_mock_inputs(mock_workspace) -> None:
    import gzip
    import numpy as np
    import io
    import tarfile
    import zipfile

    import numpy as np

    root, cfg, info = mock_workspace
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    results = root / "results"
    rng = np.random.default_rng(789)

    def _write_gct_gz(path, header, rows):
        lines = ["#1.2", f"{len(rows)}\t{len(header) - 2}", "\t".join(header)]
        for r in rows:
            lines.append("\t".join(str(x) for x in r))
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def _write_tsv_zip(path, member, df_obj):
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(member, df_obj.to_csv(sep="\t", index=False))

    # Minimal GTEx v10 median TPM GCT
    gtex_header = [
        "Name", "Description",
        "Heart_Left_Ventricle", "Brain_Cortex", "Kidney_Cortex", "Liver",
        "Liver_Hepatocyte", "Lung", "Whole_Blood", "Spleen", "Nerve_Tibial",
        "Pancreas", "Pancreas_Islets", "Colon_Sigmoid", "Cells_Cultured_fibroblasts",
    ]
    gtex_rows = [
        ["ENSG1.1", "GPX4", 180.0, 290.0, 270.0, 210.0, 175.0, 300.0, 130.0, 180.0, 315.0, 220.0, 170.0, 120.0, 500.0],
        ["ENSG2.1", "FXN", 2.8, 3.0, 2.2, 3.1, 3.4, 1.6, 0.6, 2.5, 1.9, 1.4, 1.2, 1.5, 4.0],
        ["ENSG3.1", "PRAME", 0.1, 0.2, 0.8, 0.0, 0.0, 0.05, 0.0, 0.1, 0.0, 0.0, 0.0, 0.3, 1.0],
        ["ENSG4.1", "SEPSECS", 2.5, 6.7, 8.5, 13.1, 16.0, 8.7, 1.1, 10.7, 12.3, 5.1, 6.2, 12.0, 15.0],
        ["ENSG5.1", "CD276", 12.0, 5.0, 8.0, 6.0, 5.0, 25.0, 1.0, 9.0, 27.0, 7.0, 4.0, 10.0, 150.0],
        ["ENSG6.1", "LRRC15", 0.2, 0.3, 0.1, 0.1, 0.1, 0.5, 0.0, 0.4, 0.8, 0.2, 0.1, 0.6, 200.0],
    ]
    _write_gct_gz(raw_dir / "mock_gtex.gct.gz", gtex_header, gtex_rows)

    # Minimal HPA proteinatlas / subcellular / normal IHC
    genes = ["GPX4", "FXN", "PRAME", "SEPSECS", "CD276", "LRRC15"]
    pa_df = pd.DataFrame([
        {"Gene": "GPX4", "Ensembl": "ENSG1", "Protein class": "Enzymes", "Secretome location": "", "Reliability (IH)": "Enhanced", "Gene description": "GPX4"},
        {"Gene": "FXN", "Ensembl": "ENSG2", "Protein class": "Mitochondrial", "Secretome location": "", "Reliability (IH)": "Supported", "Gene description": "FXN"},
        {"Gene": "PRAME", "Ensembl": "ENSG3", "Protein class": "Plasma proteins", "Secretome location": "", "Reliability (IH)": "Enhanced", "Gene description": "PRAME"},
        {"Gene": "SEPSECS", "Ensembl": "ENSG4", "Protein class": "Enzymes", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "SEPSECS"},
        {"Gene": "CD276", "Ensembl": "ENSG5", "Protein class": "CD markers, Predicted membrane proteins", "Secretome location": "", "Reliability (IH)": "Supported", "Gene description": "CD276"},
        {"Gene": "LRRC15", "Ensembl": "ENSG6", "Protein class": "Predicted membrane proteins", "Secretome location": "", "Reliability (IH)": "Approved", "Gene description": "LRRC15"},
    ])
    sub_df = pd.DataFrame([
        {"Gene name": "PRAME", "Reliability": "Approved", "Main location": "Plasma membrane", "Additional location": ""},
        {"Gene name": "LRRC15", "Reliability": "Supported", "Main location": "Plasma membrane", "Additional location": ""},
    ])
    ihc_df = pd.DataFrame([
        {"Gene name": "GPX4", "Tissue": "Kidney", "Cell type": "tubules", "Level": "Medium", "Reliability": "Enhanced"},
        {"Gene name": "FXN", "Tissue": "Caudate", "Cell type": "neuronal", "Level": "High", "Reliability": "Supported"},
        {"Gene name": "PRAME", "Tissue": "Bone marrow", "Cell type": "hematopoietic", "Level": "Not detected", "Reliability": "Enhanced"},
        {"Gene name": "CD276", "Tissue": "Kidney", "Cell type": "tubules", "Level": "Low", "Reliability": "Supported"},
        {"Gene name": "LRRC15", "Tissue": "Heart muscle", "Cell type": "myocytes", "Level": "Not detected", "Reliability": "Approved"},
    ])
    _write_tsv_zip(raw_dir / "mock_proteinatlas.tsv.zip", "proteinatlas.tsv", pa_df)
    _write_tsv_zip(raw_dir / "mock_subcellular.tsv.zip", "subcellular_location.tsv", sub_df)
    _write_tsv_zip(raw_dir / "mock_normal_ihc.tsv.zip", "normal_ihc_data.tsv", ihc_df)

    # DepMap expression covering mock sarcoma models + QC-excluded ACH-001275 check
    model_df = pd.read_csv(raw_dir / cfg.data.files.model.filename)
    model_ids = model_df["ModelID"].astype(str).tolist()
    expr_df = pd.DataFrame(
        {
            "GPX4 (2879)": [6.5] * len(model_ids),
            "FXN (2395)": [3.2] * len(model_ids),
            "PRAME (23532)": [7.0 if m in set(info["ewing_ids"]) else 1.5 for m in model_ids],
            "SEPSECS (51091)": [4.0] * len(model_ids),
            "CD276 (80381)": [6.2] * len(model_ids),
            "LRRC15 (131578)": [5.5] * len(model_ids),
        },
        index=model_ids,
    )
    expr_df.index.name = ""
    expr_df.to_csv(raw_dir / "mock_tw_expr.csv")

    # Minimal mock TCGA-SARC & TARGET-OS surfaceome tarballs
    tme_genes = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "ACTA2", "PDGFRB", "PTPRC", "CD3D", "CD8A", "CD68"]
    tb_genes = sorted(set(genes) | set(tme_genes))
    pat_rows, smp_rows, expr_cols = [], [], {}
    for i in range(24):
        pid = f"TCGA-TW-{i:04d}"
        sid = f"{pid}-01"
        pat_rows.append({"PATIENT_ID": pid, "SUBTYPE": "SARC_LMS" if i < 12 else "SARC_DDLS"})
        smp_rows.append({
            "PATIENT_ID": pid, "SAMPLE_ID": sid, "SAMPLE_TYPE": "Primary",
            "CANCER_TYPE_DETAILED": "Leiomyosarcoma" if i < 12 else "Dedifferentiated Liposarcoma",
            "ONCOTREE_CODE": "LMS" if i < 12 else "DDLPS",
        })
        base_caf = float(rng.normal(0.0, 1.0))
        vals = []
        for g in tb_genes:
            if g in {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "ACTA2", "PDGFRB", "LRRC15", "CD276"}:
                vals.append(float(np.exp(np.clip(5.0 + 1.5 * base_caf + rng.normal(0.0, 0.3), 0.1, 10.0))))
            else:
                vals.append(float(max(0.5, rng.lognormal(3.0, 0.8))))
        expr_cols[sid] = vals
    tb_expr = pd.DataFrame(expr_cols)
    tb_expr.insert(0, "Entrez_Gene_Id", np.arange(1, len(tb_genes) + 1))
    tb_expr.insert(0, "Hugo_Symbol", tb_genes)
    with tarfile.open(raw_dir / "mock_tcga_surf.tar.gz", "w:gz") as tf:
        for arcname, payload in (
            ("sarc/data_clinical_patient.txt", pd.DataFrame(pat_rows).to_csv(sep="\t", index=False).encode("utf-8")),
            ("sarc/data_clinical_sample.txt", pd.DataFrame(smp_rows).to_csv(sep="\t", index=False).encode("utf-8")),
            ("sarc/data_mrna_seq_v2_rsem.txt", tb_expr.to_csv(sep="\t", index=False).encode("utf-8")),
        ):
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    os_pat_rows, os_smp_rows, os_cols = [], [], {}
    for i in range(16):
        pid = f"TARGET-TW-{i:04d}"
        sid = f"{pid}-01A"
        os_pat_rows.append({"PATIENT_ID": pid})
        os_smp_rows.append({"PATIENT_ID": pid, "SAMPLE_ID": sid, "SPECIMEN_TYPE": "Primary Tumor"})
        os_cols[sid] = [float(max(0.1, rng.lognormal(2.0, 0.8))) for _ in tb_genes]
    os_expr = pd.DataFrame(os_cols)
    os_expr.insert(0, "Entrez_Gene_Id", np.arange(1, len(tb_genes) + 1))
    os_expr.insert(0, "Hugo_Symbol", tb_genes)
    with tarfile.open(raw_dir / "mock_os_surf.tar.gz", "w:gz") as tf:
        for arcname, payload in (
            ("os_target_gdc/data_clinical_patient.txt", pd.DataFrame(os_pat_rows).to_csv(sep="\t", index=False).encode("utf-8")),
            ("os_target_gdc/data_clinical_sample.txt", pd.DataFrame(os_smp_rows).to_csv(sep="\t", index=False).encode("utf-8")),
            ("os_target_gdc/data_mrna_seq_v2_rsem.txt", os_expr.to_csv(sep="\t", index=False).encode("utf-8")),
        ):
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    cfg.data.files.omics_expression.filename = "mock_tw_expr.csv"
    cfg.data.files.gtex_median_tpm.filename = "mock_gtex.gct.gz"
    cfg.data.files.hpa_proteinatlas.filename = "mock_proteinatlas.tsv.zip"
    cfg.data.files.hpa_normal_ihc.filename = "mock_normal_ihc.tsv.zip"
    cfg.data.files.hpa_subcellular.filename = "mock_subcellular.tsv.zip"
    cfg.data.files.tcga_surfaceome_tarball.filename = "mock_tcga_surf.tar.gz"
    cfg.data.files.target_os_surfaceome_tarball.filename = "mock_os_surf.tar.gz"
    cfg.statistics.therapeutic_window.enabled = True
    cfg.statistics.therapeutic_window.fetch_missing_cbioportal = False

    run_pipeline(cfg, root, steps=("preprocess", "therapeutic_window", "report"))

    for fname in (
        "therapeutic_window_dependencies.csv",
        "surfaceome_adc_cart_targets.csv",
        "therapeutic_window_summary.png",
    ):
        p = results / fname
        assert p.exists() and p.stat().st_size > 0
    assert (proc_dir / "therapeutic_window_audit.json").exists()

    report_text = (results / "report.md").read_text(encoding="utf-8")
    assert "正常臓器治療ウィンドウ・ADC/CAR-T 表面標的解析（Pillar 1: GTEx v10 + HPA）" in report_text
    assert "IHC 未測定" in report_text
    assert "patient_measured" in report_text
    assert "patient_validated" not in report_text
    assert "putative_tumor_intrinsic" in report_text
    assert "log2_tpm_p1_diff" in report_text
    assert "therapeutic_window_tier_strict_ihc" in report_text
    assert "partial_ihc_coverage" in report_text
    assert "adc_primary_screen_pass" in report_text
    assert "cart_primary_screen_pass" in report_text
    assert "cart_tumor_intrinsic_screen_pass" in report_text
    assert "n_adc_pass_patient_unmeasured" in report_text
    assert "n_adc_pass_ihc_unmeasured" in report_text
    assert "pan_sarcoma_proxy_for_MFS" in report_text
    assert "adc_eligible" not in report_text and "cart_eligible" not in report_text
    assert "RSEM 生値から GTEx v10 TPM" in report_text or "NEVER subtracted" in report_text
    assert "GTEx v10" in report_text and "Human Protein Atlas (HPA)" in report_text

    # Confirm strict new columns in generated CSVs
    surf_out = pd.read_csv(results / "surfaceome_adc_cart_targets.csv")
    assert "patient_measured" in surf_out.columns
    assert "patient_validated" not in surf_out.columns
    assert "adc_eligible" not in surf_out.columns
    assert "cart_eligible" not in surf_out.columns
    for col in (
        "antigen_modality_class",
        "adc_primary_screen_pass",
        "cart_primary_screen_pass",
        "cart_tumor_intrinsic_screen_pass",
        "extracellular_access_verified",
        "tcga_compartment_class",
        "target_os_compartment_class",
        "therapeutic_window_tier_strict_ihc",
        "partial_ihc_coverage",
    ):
        assert col in surf_out.columns
    assert not any("log2fc" in c.lower() for c in surf_out.columns)

    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["therapeutic_window_audit"]["research_use_only"] is True
    assert meta["generated_files"]["therapeutic_window_summary"] == "therapeutic_window_summary.png"
    for k in (
        "gtex_v10_median_tpm",
        "hpa_proteinatlas",
        "hpa_normal_ihc",
        "hpa_subcellular_location",
        "tcga_sarc_surfaceome_tarball",
        "target_os_surfaceome_tarball",
    ):
        assert k in meta["input_hashes"]


def test_e2e_with_scrna_dissection_mock_inputs(mock_workspace) -> None:
    """E2E test for Item 3 scRNA-seq dissection step + report + metadata wiring."""
    import gzip
    import numpy as np

    root, cfg, _ = mock_workspace
    scrna_dir = root / "data" / "raw" / "scrna"
    scrna_dir.mkdir(parents=True, exist_ok=True)
    results = root / "results"
    proc_dir = root / "data" / "processed"

    # Build minimal GSE131309 Smart-seq2 mock (3 patients x 6 Malignant & 6 Macrophage & 6 CAF)
    rows = []
    cell_cols = []
    for sp in ("SyS1", "SyS2", "SyS3"):
        for ct, n_c in (("Malignant", 10), ("Macrophage", 10), ("Fibroblast", 10)):
            for i in range(n_c):
                cid = f"{sp}_{ct}_{i}"
                cell_cols.append(cid)
                rows.append((cid, sp, ct))
    ann_df = pd.DataFrame(rows, columns=["title", "characteristics: sample", "characteristics: cell.type"])
    ann_df.to_csv(
        scrna_dir / "GSM3770931_SyS.tumors_cell.annotations.csv.gz",
        index=False,
        compression="gzip",
    )
    lines = ["," + ",".join(cell_cols)]
    gene_profiles = {
        "GPX4": [40 if "_Malignant_" in c else 38 for c in cell_cols],
        "ADAM12": [4 if "_Malignant_" in c else (35 if "_Fibroblast_" in c else 1) for c in cell_cols],
        "PRAME": [30 if "_Malignant_" in c else 1 for c in cell_cols],
        "GAPDH": [100] * len(cell_cols),
    }
    for g, vals in gene_profiles.items():
        lines.append(g + "," + ",".join(str(v) for v in vals))
    with gzip.open(scrna_dir / "GSM3770931_SyS.tumors_counts.csv.gz", "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    cfg.statistics.scrna_dissection.enabled = True
    cfg.statistics.scrna_dissection.gse152048_samples = []
    run_pipeline(cfg, root, steps=("preprocess", "scrna_dissection", "report"))

    for fname in (
        "scrna_compartment_expression.csv",
        "scrna_target_origin_audit.csv",
        "scrna_tme_domain_shift.csv",
        "scrna_dissection_summary.png",
    ):
        p = results / fname
        assert p.exists() and p.stat().st_size > 0
    assert (proc_dir / "scrna_dissection_audit.json").exists()

    audit = json.loads(
        (proc_dir / "scrna_dissection_audit.json").read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 token: {c}")),
    )
    assert audit["research_use_only"] is True
    assert audit["no_cell_level_pseudoreplication"] is True
    assert audit["cohorts"]["GSE131309_SS_SmartSeq2"]["annotation_source"] == "author_annotated"

    orig_df = pd.read_csv(results / "scrna_target_origin_audit.csv")
    assert not orig_df.empty
    assert (orig_df["n_patients_paired"] == 3).all()
    assert not np.isinf(orig_df.select_dtypes(include=[np.number]).to_numpy()).any()

    report_text = (results / "report.md").read_text(encoding="utf-8")
    assert "単一細胞 RNA-seq（scRNA-seq）による悪性細胞 vs 微小環境（TME）分離" in report_text
    assert "author_annotated" in report_text
    assert "marker_inferred" in report_text

    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["scrna_dissection_audit"]["research_use_only"] is True
    assert meta["generated_files"]["scrna_dissection_summary"] == "scrna_dissection_summary.png"
    assert "scrna_gse131309_ss2_counts" in meta["input_hashes"]
