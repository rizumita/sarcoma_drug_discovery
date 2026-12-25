# Phase 3 開発計画（`sarcoma_drug_discovery` 継続開発）

> **位置づけ・免責**: 本計画は公開オミクス・薬剤感受性・実患者データに基づく**研究用仮説生成および外部検証**のための開発設計書です。医療助言・診療推奨ではありません。

## 1. リポジトリ分割方針（なぜ Phase 3A・3B はここで継続するか）

| フェーズ | 内容 | リポジトリ | 理由 |
| :--- | :--- | :--- | :--- |
| **Phase 3A** | 独立外部検証（CTRP v2 ＋ GDSC） | **`sarcoma_drug_discovery`（継続）** | 既存コホート定義（`preprocess_summary.json`）・HC3 交絡補正（`analyze_confounders.py`）・レポート／ドシエ基盤をそのまま再利用し、統計定義のズレや二重管理を防ぐため |
| **Phase 3B** | 実患者コホート照合（TCGA-SARC 等） | **`sarcoma_drug_discovery`（継続）** | 肉腫のサブタイプ定義・`GPX4`/セレノシステイン軸・`EMC2`/`MMGT1` 仮説と直結しており、同一パイプラインで再現性を担保するため |
| **Phase 3C** | 全がん種対応 公開データ横断 QC 監査ツール | **`~/Workspace/cancer_screen_qc`（新規別リポジトリ）** | 肉腫固有の創薬探索から独立させ、全がん種対象・`pip`/`uv` 単体で世界中の研究者が使える汎用 OSS とするため |

---

## 2. Phase 3A：独立外部検証（CTRP v2 ＋ GDSC）

### 目的
1. 外部レビューで唯一の C 評価だった **「独立検証」** を正面から解消する。
2. PRISM 24Q2 に未収載だった **直接 GPX4 阻害剤（`RSL3`, `ML210`, `ML162` 等）** の肉腫選択性を独立スクリーニングデータで直接検証する。
3. PRISM と **非重複の細胞株（真の独立株）** を分離して再現率を評価する。

### データソース
- **CTRP v2**（Broad Institute / NCI CTD²）
  - アーカイブ: `CTRPv2.0_2015_ctd2_ExpandedDataset.zip`（`caftpd.nci.nih.gov/pub/OCG-DCC/CTD2/Broad/CTRPv2.0_2015_ctd2_ExpandedDataset/` または ORCESTRA / Zenodo ミラー）
  - 主利用ファイル: `v20.data.curves_post_qc.txt`, `v20.meta.per_compound.txt`, `v20.meta.per_cell_line.txt`, `v20.meta.per_experiment.txt`
- **GDSC2**（Wellcome Sanger Institute）
  - バルク配布: `https://www.cancerrxgene.org/downloads/bulk_download`（例: `GDSC2_fitted_dose_response_27Oct23.xlsx`）
  - モデル照合メタデータ: Sanger Cell Model Passports（`SangerModelID` ↔ DepMap `ModelID`）

### 細胞株 ID マッピングと独立性分離
- `Model.csv` の `SangerModelID`、`StrippedCellLineName`、`RRID` を優先順で照合し、同一 `PatientID` の重複を除去する。
- すべての検証テーブルで以下 3 区分を明示的に分離して出力する：
  1. **全肉腫株（All）**
  2. **PRISM 重複株（Overlap with PRISM）**
  3. **PRISM 非重複株（Strictly Independent — Non-PRISM）**

### コア検証課題
1. **CTRP v2 直接 GPX4 阻害剤・フェロトーシス誘導剤検証**
   - 対象化合物: `1S,3R-RSL-3` (`RSL3`), `ML210`, `ML162`, `erastin`, `FIN56`（収載確認）等
   - 比較群: `pan_sarcoma`、**Ewing 除外後**、サブタイプ別（Ewing / UPS / Synovial / Osteo / Lipo / RMS） vs 非肉腫固形がん
   - 統計出力: AUC 差・**95% CI (Welch)**・Welch p・MWU p・対象パネル内 BH-FDR（範囲明記）・**HC3 交絡補正**（培養形態・増殖速度・年齢・性別）
   - 連携検証: DepMap CRISPR `GPX4`/セレノシステイン軸スコア（`seleno_core_score`）との Spearman 相関
2. **GDSC2 / CTRP v2 既存薬候補クロス検証**
   - 対象薬剤: `TALAZOPARIB`, `OLAPARIB`, `MELPHALAN`, `METHOTREXATE`, `TOPOTECAN`, `NIRAPARIB`, `VORELOXIN`, `TRIFLURIDINE`（各データセットへの収載有無を明示）
   - 注目ポイント: PRISM で見られた `TALAZOPARIB` vs `OLAPARIB` の効力差、および `TRIFLURIDINE` が別データセットに収載されている場合の独立再現性

### 実装設計
- 新規モジュール: `src/sarcoma_drug_discovery/analyze_external_validation.py`
- CLI ステップ: `--steps external_val`（`sensitivity` の後、`report` の前）
- 出力ファイル（`results/`、`data/processed/`）:
  - `results/external_ctrp_gpx4_validation.csv`
  - `results/external_gdsc_drug_validation.csv`
  - `results/external_cell_line_overlap.csv`
  - `results/external_validation_summary.png`
  - `data/processed/external_val_audit.json`
- テスト:
  - `tests/test_analyze_external_validation.py`（ID マッピング、非重複分離、95% CI、欠損ファイル安全処理）
  - `tests/test_e2e.py`（モックワークスペースでの `--steps external_val report` 統合テスト）

---

## 3. Phase 3B：実患者コホート照合（TCGA-SARC ＋ 小児肉腫拡張枠）

### 目的
培養細胞（2D）で見つかった脆弱性仮説が、**実際の肉腫患者腫瘍**でも一貫した発現パターン・予後関連・免疫環境を示すかを橋渡し検証する。

### データソース
- **TCGA-SARC（成人軟部肉腫、約 250–260 例）**
  - cBioPortal Study ID: `sarc_tcga_pan_can_atlas_2018`（DataHub tarball / REST API）
  - 主サブタイプ: UPS, DDLPS, LMS, MFS, SS, MPNST 等
  - 取得データ: RNA-seq 発現行列、臨床メタデータ（組織型・年齢・性別・グレード）、生存データ（OS / DFS / PFI）、体細胞変異・CN
- **Phase 3B-2（任意拡張枠）：小児・AYA 肉腫コホート**
  - TCGA-SARC は成人軟部肉腫中心であり **Ewing 肉腫・横紋筋肉腫・骨肉腫はカバーされない**ため、`TARGET-OS`（骨肉腫）等の別公開コホートを明確に別枠で扱う。

### コア検証課題
1. **経路スコアの実患者サブタイプ分布と細胞株整合性**
   - `GPX4`/セレノシステイン生合成（`PSTK`, `SEPSECS`, `TXNRD1`, `SECISBP2`, `EEFSEC`, `SEPHS2`, `GPX4`）、Fe-S（`FXN`, `GLRX3`）、EMT（`ZEB2`）、RMS 候補（`EMC2`, `MMGT1`）のサブタイプ別発現分布を DepMap 細胞株プロファイルと比較。
2. **生存解析（予後関連）**
   - Kaplan-Meier 曲線（log-rank 検定）＋ **年齢・性別・組織型（および入手可能なら腫瘍グレード）を調整した多変量 Cox 比例ハザード回帰**。
   - 多重検定補正（対象経路パネル内 BH-FDR）とハザード比の **95% CI** を必須出力。
3. **腫瘍免疫微小環境との相関**
   - 公開免疫シグネチャ（T 細胞・マクロファージ・IFN-γ スコア等）や間質スコアと、セレノシステイン/フェロトーシス経路スコアの相関解析。

### 実装設計
- 新規モジュール: `src/sarcoma_drug_discovery/analyze_patient_cohort.py`
- CLI ステップ: `--steps patient_cohort`（`external_val` の後、`report` の前）
- 依存ライブラリ確認: 生存解析用に `lifelines`（または `statsmodels` の PHReg）の追加要否を実装前に判断。
- 出力ファイル:
  - `results/patient_tcga_sarc_pathway_scores.csv`
  - `results/patient_tcga_sarc_survival.csv`
  - `results/patient_tcga_sarc_summary.png`
  - `data/processed/patient_cohort_audit.json`
- テスト:
  - `tests/test_analyze_patient_cohort.py`
  - `tests/test_e2e.py`（モック TCGA での統合テスト）

---

## 4. マイルストーンと品質ゲート

| マイルストーン | 到達状態 | 必須品質基準 |
| :--- | :--- | :--- |
| **M1: Phase 3A 実装・実データ検証 (`v0.2`)** | CTRP v2（直接 GPX4 阻害剤）＋ GDSC2 検証完了、外部レビュー反映 | 全指標に **95% CI・FDR スコープ・PRISM 非重複独立株の分離**、自動テスト全通過 |
| **M2: Phase 3B 実装・実患者照合 (`v0.3`)** | TCGA-SARC 照合・生存解析完了（小児肉腫の非カバーを明記） | 多変量調整（年齢・性別・組織型）、比例ハザード仮定チェック、再現 CSV 出力 |
| **M3: `cancer_screen_qc` 連携・外部共有** | 別リポジトリ `~/Workspace/cancer_screen_qc` と横断 QC 結果を相互参照 | プレプリント / 研究機関への続報共有に耐える再現性パッケージ |

## 5. リスクと留意事項
- CTRP v2 の FTP URL はネットワーク環境によって接続が不安定な場合があるため、HTTPS ミラーまたは手動配置（`data/raw/`）＋ SHA-256 検証に対応する。
- GDSC2 の一括ダウンロードはポータル規約・バージョン日付に注意し、使用バージョンと SHA-256 を `run_metadata.json` に記録する。
- TCGA-SARC などの実患者データは「組織内の正常細胞・免疫細胞が混ざったバルク RNA-seq」であるため、純粋な培養細胞株との直接比較時は腫瘍純度（tumor purity）の限界を明記する。
