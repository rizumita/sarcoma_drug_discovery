# Sarcoma Drug Discovery Pipeline (Clinical Priority Edition — Phase 1–3)

> [!IMPORTANT]
> **重要な位置づけ・免責（Research Use Only / Disclaimer）**
>
> - 本リポジトリは、公開の 2D がん細胞株データセット（DepMap Public 24Q4、PRISM Repurposing Public 24Q2、PRISM Secondary 19Q4、臨床 PK 文献参照値）を用いて再現可能な探索を行う**研究用仮説生成パイプライン**です。
> - 本ツールおよびその出力は**医療助言・診療推奨ではなく、臨床効果や正常臓器安全性を証明するものではありません**。実際の診断・治療・服薬判断には絶対に使用しないでください。
> - 既知の肉腫関連薬（例: メルファラン、トポテカン、タラゾパリブ等）が上位に再同定される結果はパイプラインの**陽性対照（妥当性確認）**であり、比較的未開拓な研究仮説（例: ユーイング肉腫に対するトリフルリジン／ロンサーフ、汎肉腫の `GPX4`/セレノシステイン軸、横紋筋肉腫の `EMC2`/`MMGT1`）とは明確に区別して解釈します。
>
> *Disclaimer (EN): This repository provides a reproducible computational pipeline for research hypothesis generation using public 2D cell-line omics and drug-screening datasets. It does not constitute medical advice, clinical guidance, or proof of clinical efficacy/safety. Re-identifying established sarcoma drugs serves as positive-control validation and is distinguished from underexplored research hypotheses.*

DepMap および PRISM 公開オミクスデータセットを用い、ヒト肉腫（軟部肉腫・骨肉腫および主要サブタイプ）に特異的な以下2つを再現可能に探索・ランク付けする解析パイプラインです。

1. **肉腫特異的治療標的遺伝子（脆弱性）**: 非肉腫固形がんに対する選択性が高く、共通必須遺伝子を除外した CRISPR Chronos 依存遺伝子。
2. **ドラッグ・リポジショニング候補（承認済み既存薬最優先）**: FDA / 日本（PMDA）承認済みかつ撤退薬（`Withdrawn`）を除外した既存薬を中心に、標的裏付け（`target_match` + MoA 方向性）と臨床転用区分（国内承認済み適応外 / FDA承認・国内未承認 / 既知標準薬）で優先順位付け。

実データ解析の統合サマリーは [docs/executive_summary_ja.md](docs/executive_summary_ja.md)（日本語）/ [docs/executive_summary_en.md](docs/executive_summary_en.md)（English）、プレプリント原稿ドラフト・想定査読 Q&A は [docs/manuscript/sarcoma_integrative_preprint.md](docs/manuscript/sarcoma_integrative_preprint.md) / [docs/manuscript/reviewer_qa_and_limitations.md](docs/manuscript/reviewer_qa_and_limitations.md)、前臨床ウェット検証プロトコル案は [docs/wet_lab_validation_protocol_ja.md](docs/wet_lab_validation_protocol_ja.md) / [docs/wet_lab_validation_protocol_en.md](docs/wet_lab_validation_protocol_en.md)、引用情報は [CITATION.cff](CITATION.cff)、設計・仕様の詳細は [docs/sarcoma_drug_discovery_spec.md](docs/sarcoma_drug_discovery_spec.md) を参照してください。

## 関連4リポジトリ・ポートフォリオ

| リポジトリ | 役割 | 主な検証・成果物 | 自動テスト | ライセンス |
| :--- | :--- | :--- | :---: | :---: |
| **`sarcoma_drug_discovery`**（本リポジトリ） | 肉腫標的・承認済み既存薬探索、外部検証、実患者照合、正常臓器安全性・ADC/CAR-T 一次探索、scRNA-seq 悪性/TME 分離 | Phase 1–3A/3B、Tracks A/C、Pillar 1、`scrna_dissection` | 140 | MIT |
| **`sarcoma_rna_classifier`** | 290 遺伝子・サンプル内正規化による RNA サブタイプ分類 & OOD 検出 | 内部 CV、DepMap 転移、NCBI GEO 4 コホートゼロショット外部検証 | 17 | MIT |
| **`sarcoma_qsp_simulator`** | 臨床 PK/PD 腫瘍増殖（Pillar 2）・5 状態フェロトーシス ODE（Pillar 3）・第 II 相設計参照 | 10 剤 PTA、Bliss/Loewe 参照併用、5 分割 OOF 較正、Simon 2-stage | 28 | MIT |
| **`cancer_screen_qc`** (`v0.1.1`) | 汎がん細胞株・薬剤スクリーンの自動 QC 監査 CLI | 系統×融合/曲線 QC 監査、コミュニティ共有ドラフト 2 本（手動レビュー前提） | 35 | MIT |

## セットアップ

```bash
uv sync
```

## データ配置（自動取得または手動配置）

`config.yaml` の `data.files.*.url` に固定リリース URL を指定して実行するか、以下のファイルを `data/raw/` に手動配置してください。

- `Model.csv`
- `CRISPRGeneEffect.csv`
- `CRISPRInferredCommonEssentials.csv`
- `Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv`
- `Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv`

（任意）日本国内（PMDA）の承認情報を正確に照合するため、`data/reference/pmda_approved.csv` を配置できます。学術利用（非商用）環境では、KEGG DRUG REST API から再現可能に自動生成できます（`REMARK` の `Product: ...<JP...>` タグで厳密判定）：

```bash
uv run sarcoma-build-pmda-ref --config config.yaml
```

| カラム名 | 必須 | 説明 |
| :--- | :---: | :--- |
| `drug_name` | ○ | 一般名（塩除去・小文字正規化で照合） |
| `inchikey` | △ | 構造識別子（最優先照合キー） |
| `pmda_approved` | ○ | 日本国内での薬事承認有無 (`true`/`false`) |
| `approved_indications` | △ | 国内承認適応症 |
| `is_oncology` | △ | 他がん種適応の有無 |
| `is_sarcoma_approved` | △ | 肉腫適応の有無 |
| `route` | △ | 投与経路（外用・点眼等の警告補助） |

## 実行コマンド

一括実行:

```bash
uv run sarcoma-pipeline --config config.yaml
```

ステップ別実行（例: 手動配置済みデータに対して `preprocess` 以降を実行）:

```bash
uv run sarcoma-pipeline --config config.yaml --steps preprocess targets drugs report
```

強制再取得:

```bash
uv run sarcoma-pipeline --config config.yaml --steps fetch --force-fetch
```

利用可能な `--steps`: `fetch`, `preprocess`, `targets`, `drugs`, `secondary`, `biomarkers`, `pk`, `confounders`, `fusions`, `pathways`, `dossiers`, `sensitivity`, `external_val`, `patient_cohort`, `sl_resistance`, `pediatric_cohort`, `therapeutic_window`, `scrna_dissection`, `report`

（任意）臨床到達濃度（`unbound Cmax`）参照テーブルは Liston & Davis (*Clin Cancer Res* 2017, `PMC5511563`) + FDA 添付文書補完から生成できます：

```bash
uv run sarcoma-build-pk-ref --config config.yaml
```

## テスト

```bash
uv run pytest -v
```

## 主な出力 (`results/`)

- `target_genes_{subtype_slug}.csv`: 全検定遺伝子の統計量・依存株数・`is_priority_target`（`biomarkers` 実行時は mRNA 発現検証カラム付与）
- `drug_candidates_all_{subtype_slug}.csv`: 全薬剤候補（除外フラグ・承認情報・Tier・Secondary 指標付き）
- `drug_candidates_approved_{subtype_slug}.csv`: 承認済み有意候補（Tier 1 / 2a / 2b）
- `biomarker_expression_drug_correlations.csv`: 発現バイオマーカー（`SLFN11` 等）× 臨床薬感受性の相関解析（`biomarkers` 実行時）
- `biomarker_genetic_drug_stratification.csv`: 遺伝子変異・コピー数バイオマーカー（`TP53`, `MDM2`, `RB1`, `CDKN2A`, `ATRX` 等）による臨床薬感受性層別化（`biomarkers` 実行時）
- `volcano_targets_{subtype_slug}.png`, `volcano_drugs_{subtype_slug}.png`
- `heatmap_targets.png`, `heatmap_drugs.png`, `biomarker_summary.png`, `pk_feasibility_scatter.png`, `fusion_rms_stratification.png`, `pathway_selenocysteine_heatmap.png`
- `fusion_cell_line_catalog.csv`, `fusion_rms_crispr_comparison.csv`, `fusion_rms_prism_comparison.csv`: 融合遺伝子カタログ・FP-RMS vs FN-RMS 層別化比較（`fusions` 実行時）
- `pathway_enrichment_crispr.csv`, `pathway_selenocysteine_genes.csv`, `pathway_redox_drugs.csv`, `pathway_seleno_drug_correlations.csv`: キュレーション済み経路エンリッチメント・セレノシステイン/GPX4/Fe-S 深掘り・レドックス薬剤監査・依存性カップリング（`pathways` 実行時）
- `dossiers/index.md`, `dossiers/dossier_{slug}.md`, `dossiers/dossier_{slug}.png`: 上位候補の臨床1ページ視覚ドシエ（`dossiers` 実行時）
- `sensitivity_primary_secondary_overlap.csv`, `sensitivity_slfn11_stratified.csv`, `sensitivity_gpx4_ewing_excluded.csv`, `sensitivity_osteosarcoma_qc_excluded.csv`: Primary–Secondary 重複、`SLFN11` サブタイプ層別/調整、`GPX4`/セレノシステイン Ewing 除外感度分析（95% CI・HC3・パネルBH-FDR）、骨肉腫 QC 不一致株除外感度分析（`sensitivity` 実行時）
- `external_ctrp_gpx4_validation.csv`, `external_gdsc_drug_validation.csv`, `external_cell_line_overlap.csv`, `external_validation_summary.png`: Phase 3A 独立外部検証 — CTRP v2 直接 `GPX4` 阻害剤・GDSC1/GDSC2 検証および PRISM 非重複独立株分離（`external_val` 実行時）
- `patient_tcga_sarc_pathway_scores.csv`, `patient_tcga_sarc_survival.csv`, `patient_tcga_sarc_tme_correlations.csv`, `patient_tcga_sarc_summary.png`: Phase 3B 実患者コホート照合 — TCGA-SARC（成人軟部肉腫）のサブタイプ横断発現、OS/PFS 生存解析（KM・多変量 Cox・比例ハザード検証）、TME/増殖相関（`patient_cohort` 実行時；ユーイング肉腫・横紋筋肉腫・骨肉腫は対象外）
- `sl_genetic_dependencies.csv`, `resistance_crispr_combinations.csv`, `resistance_expression_markers.csv`, `sl_resistance_summary.png`: 遺伝的合成致死・陽性対照検証および薬剤耐性株における副次的感受性/併用標的・耐性発現マーカー解析（`sl_resistance` 実行時）
- `pediatric_target_os_pathway_summary.csv`, `pediatric_target_os_survival.csv`, `pediatric_target_os_tme_correlations.csv`, `pediatric_target_os_summary.png`: 小児/AYA 骨肉腫（TARGET GDC `os_target_gdc`）のシグネチャ発現ランク・TME 相関・DepMap 骨肉腫一致度（`ACH-001275` 除外/全株併記）および打ち切り欠落監査付き OS 解析（`pediatric_cohort` 実行時）
- `therapeutic_window_dependencies.csv`, `surfaceome_adc_cart_targets.csv`, `therapeutic_window_summary.png`: Pillar 1 正常臓器治療ウィンドウ（GTEx v10 重要臓器・細胞種別 TPM ＋ HPA 正常組織 IHC 信頼度ティア；IHC 未測定・`partial_ihc_coverage` は安全とみなさず、`therapeutic_window_tier_strict_ihc` で `Enhanced`/`Supported` のみ厳格判定）および厳格 HPA 表面プロテオーム ADC/CAR-T 候補探索（HPA `Uncertain` 局在は `validated_plasma_membrane` から厳格除外；一次計算スクリーニング通過フラグ `adc_primary_screen_pass` / `cart_primary_screen_pass` / `cart_tumor_intrinsic_screen_pass` と `extracellular_access_verified=False` 分離、`patient_measured`・`putative_tumor_intrinsic` vs `caf_stroma_enriched`・`tcga_compartment_class` / `target_os_compartment_class`・疑似カウント発現比 `log2_tpm_p1_diff`；`therapeutic_window` 実行時）
- `scrna_compartment_expression.csv`, `scrna_target_origin_audit.csv`, `scrna_tme_domain_shift.csv`, `scrna_dissection_summary.png`: 公開患者 scRNA-seq（`GSE131309` 滑膜肉腫・`author_annotated`、`GSE152048` 骨肉腫・`marker_inferred`）の**患者単位擬似バルク**（`patient × cell_type`、`log2(CP10K+1)`、細胞疑似反復ゼロ）による `GPX4`/フェロトーシス軸・表面標的の由来分離および TME 除去ドメインシフト試験（`scrna_dissection` 実行時；監査メタデータ: `data/processed/scrna_dissection_audit.json`）
- `report.md`: 臨床共有向けサマリーレポート（ポジティブコントロール確認・限界・引用情報含む）
- `run_metadata.json`: 実行日時、`config.yaml` スナップショット、入力 SHA-256、除外件数、バージョン情報

## 解析の限界（Limitations）

- 対照群は非肉腫固形がん細胞株であり、**正常臓器毒性は評価対象外**です。
- 肝代謝プロドラッグ（イホスファミド、シクロホスファミド、ダカルバジン等）は 2D 培養で偽陰性となり得ます。
- 免疫療法・腫瘍微小環境依存薬・併用療法はスコープ外です。
- 臨床 PK 評価はピーク遊離濃度（`unbound Cmax / IC50`）ベースであり、曝露動態（AUC・半減期・腫瘍内集積）および正常臓器毒性は自動評価対象外です（mRNA 発現検証は `biomarkers`、ピーク PK 照合は `pk` で実装済み）。
- KEGG REST API（`enable_kegg_api`）は学術利用（非商用）限定のため既定で `false` です。

## ライセンス・データ出典（License & Data Attribution）

- **本リポジトリのソースコード**: MIT License（[LICENSE](LICENSE)）
- **外部公開データセット（元データの利用規約に従います）**:
  - **DepMap Public 24Q4**（Tsherniak et al., *Cell* 2017; Meyers et al., *Nature Genetics* 2017; Dempster et al., *Genome Biology* 2021）
  - **PRISM Repurposing Public 24Q2 / Secondary 19Q4**（Corsello et al., *Nature Cancer* 2020）
  - **TCGA-SARC PanCancer Atlas 2018**（cBioPortal REST API `sarc_tcga_pan_can_atlas_2018`、Cancer Genome Atlas Research Network, *Cell* 2017）
  - **TARGET GDC Osteosarcoma 2025**（cBioPortal REST API `os_target_gdc`、mRNA TPM プロファイル `os_target_gdc_mrna_seq_tpm`；小児/AYA 骨肉腫のみ。ユーイング肉腫・横紋筋肉腫の公開バルク RNA-seq は cBioPortal 上で利用不可）
  - **GTEx v10**（`GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz`、GTEx Consortium, *Science* 2020；バルク重要臓器 9 系統・23 組織＋`Liver_Hepatocyte`/`Pancreas_Islets` 等の細胞種別中央値 TPM）
  - **Human Protein Atlas (HPA)**（`proteinatlas.tsv.zip`, `normal_ihc_data.tsv.zip`, `subcellular_location.tsv.zip`；Uhlén et al., *Science* 2015；CC BY-SA 3.0 / 4.0 ライセンスに従い利用）
  - **公開 scRNA-seq コホート**: `GSE131309` 滑膜肉腫（Jerby-Arnon et al., *Nature Medicine* 2021；`author_annotated`）、`GSE152048` 骨肉腫（Zhou et al., *Nature Communications* 2020；`marker_inferred`）
  - **臨床 PK 参照値**: Liston & Davis (*Clin Cancer Res* 2017, `PMC5511563`) および FDA 添付文書・臨床薬理レビュー
  - **KEGG DRUG REST API**（`sarcoma-build-pmda-ref` / `enable_kegg_api`、既定 `false`）: 学術利用（非商用）限定ライセンス。生成物・再配布時は元データの利用規約を確認してください。
- **統合研究サマリー**: [docs/executive_summary_ja.md](docs/executive_summary_ja.md)（日本語）/ [docs/executive_summary_en.md](docs/executive_summary_en.md)（English）
