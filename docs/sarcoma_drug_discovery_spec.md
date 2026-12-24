# プロジェクト指示書：肉腫（Sarcoma）創薬標的・承認済み既存薬探索パイプライン（Phase 1 - Clinical Priority Edition）

## 1. 目的（Objective）
Broad Instituteの公開オミクスデータセット **DepMap** を用い、ヒト肉腫（軟部肉腫・骨肉腫および各サブタイプ）に特異的な以下の2つを統計的かつ再現可能に抽出・ランキングするPython解析パイプラインを構築する。

1. **新規治療標的遺伝子（脆弱性）**: 肉腫細胞株でのみノックアウト時に強い致死性を示す遺伝子（正常細胞・他がん種への毒性が低い候補）
2. **ドラッグ・リポジショニング候補（承認済み既存薬を最優先）**: すでにFDAや日本で承認・上市されている臨床薬（`Launched` / `Approved`）の中から、肉腫細胞株に対して特異的に高い感受性を示す薬剤を最優先で抽出・ランク付けする。

最終的には、大学病院の専門医やウェット（細胞実験）の研究者にそのまま共同研究・特定臨床研究の根拠として共有できるレベルのレポートを自動生成することを目指す。

---

## 2. 技術スタック・環境
- **言語**: Python 3.11+
- **パッケージ管理**: `uv`（`pyproject.toml` で依存関係を管理）
- **主要ライブラリ**: `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`, `requests`, `pydantic`, `pytest`
- **実行環境**: ローカル環境（メモリ効率を考慮し、大規模CSVの読み込みには `polars` または `pandas` の適切なdtype指定・チャンク処理を使用すること）

---

## 3. ディレクトリ構成
```text
sarcoma-drug-discovery/
├── pyproject.toml
├── README.md                  # セットアップ・実行手順・解析手法の説明
├── config.yaml                # 対象サブタイプ、統計閾値、Tier重み付け設定
├── data/
│   ├── raw/                   # ダウンロードしたDepMap生データ（.gitignore対象）
│   ├── reference/             # （任意）手動配置する日本承認薬リスト等
│   └── processed/             # 前処理済みデータ
├── src/
│   ├── fetch_data.py          # DepMapデータの自動取得・整合性チェック
│   ├── preprocess.py          # 肉腫サブタイプの分類・欠損値処理・データ結合
│   ├── analyze_targets.py     # CRISPRデータを用いた肉腫特異的標的遺伝子の探索
│   ├── analyze_drugs.py       # PRISMデータを用いた既存薬探索・承認薬優先ランク付け
│   ├── drug_approval.py       # FDA/PMDA承認ステータス照合モジュール（キャッシュ対応）
│   └── generate_report.py     # 可視化（図表）とMarkdownサマリーレポートの生成
├── results/                   # 出力CSV、プロット画像、最終レポート
└── tests/                     # モックデータを用いた単体テスト
```

---

## 4. 実装要件（ステップ別）

### Step 1: データ取得 (`src/fetch_data.py`)
DepMap Public（最新の安定リリース）から以下のファイルを取得し、`data/raw/` に保存する仕組みを実装する。
- `Model.csv`: 細胞株のメタデータ（がん種・サブタイプ情報）
- `CRISPRGeneEffect.csv`: 全遺伝子CRISPRノックアウト効果（Chronosスコア）
- `CRISPRInferredCommonEssentials.csv`: 共通必須遺伝子リスト（毒性除外用）
- PRISM薬剤感受性データおよび化合物メタデータ（`clinical_phase`、`moa`、`target`、`indication` 等を含む最新ファイル）

※ 自動ダウンロードURLが変更・制限されている場合に備え、手動配置時のパス検証と明確なエラーメッセージ・ダウンロード案内を表示するフォールバックを実装すること。

### Step 2: 前処理と肉腫サブタイプ抽出 (`src/preprocess.py`)
- `Model.csv` から `OncotreeLineage` が `"Soft Tissue"` または `"Bone"` に該当する細胞株を「肉腫群（Sarcoma）」として抽出する。
- `OncotreePrimaryDisease` / `OncotreeSubtype` に基づき、細胞株数が一定以上（`config.yaml` で設定、デフォルト `n >= 5`）の主要サブタイプごとにグループ分けを行う。
- 対照群（Control）として、肉腫以外の全固形がん細胞株を設定する。

### Step 3: 標的遺伝子探索 (`src/analyze_targets.py`)
肉腫全体および各サブタイプごとに、以下を実行する。
1. **群間比較**: 肉腫群 vs 対照群で各遺伝子のCRISPRスコアを比較（Welchのt検定およびMann-Whitney U検定）。
2. **多重検定補正**: Benjamini-Hochberg法でFDR（q-value）を算出。
3. **効果量（Effect Size）**: 平均差（Mean Difference）および Cohen's d を算出。
4. **偽陽性（毒性）フィルタリング**:
   - `CRISPRInferredCommonEssentials` に含まれる遺伝子を除外。
   - 対照群での平均スコアが一定値以上かつ、肉腫群での平均スコアが -0.5 未満の候補を優先抽出。
5. 結果を `results/target_genes_{subtype}.csv` に保存。

### Step 4: 承認済み既存薬を最優先した薬剤探索 (`src/analyze_drugs.py`, `src/drug_approval.py`)
PRISM薬剤感受性データを用いて、Step 3と同様の統計比較（Welchのt検定、Mann-Whitney U検定、FDR、効果量）を行ったうえで、**臨床転用の実現可能性（承認ステータス）に基づく優先度付け**を実装する。

1. **化合物メタデータ結合**:
   - 薬剤名（一般名）、既知の標的遺伝子（`target`）、作用機序（`moa`）、適応症（`indication`）、臨床開発フェーズ（`clinical_phase`）を結合する。
   - Step 3で抽出した肉腫特異的標的遺伝子と `target` が一致するペアに `target_match = True` を付与する。

2. **FDA / 日本（PMDA）承認ステータスの照合 (`src/drug_approval.py`)**:
   - PRISMの `clinical_phase` を正規化し、`Launched`（または `Approved` / `Phase 4`）を「承認済み（`is_approved = True`）」として判定する。
   - 上位候補（例: FDR < 0.1 かつ効果量が閾値以上の薬剤）について、公開API（KEGG DRUG API や ChEMBL API 等）または `data/reference/` のローカル参照リストを用いて、**FDA承認（`fda_approved`）および日本国内承認（`pmda_approved`）の有無**を照合・付与する。
   - APIレート制限対策としてローカルキャッシュ（JSON/SQLite）を実装し、オフライン環境やAPIエラー時は `clinical_phase == "Launched"` のみで安全にフォールバックすること。

3. **臨床転用優先度（Tier分類）とランキング**:
   統計的有意性（`FDR < config.fdr_threshold` かつ 肉腫群で感受性が高い）を満たす薬剤を、以下のTierに分類し、**Tier昇順 → 効果量・FDRの強い順** でソートする。
   - **Tier 1（最優先・即戦力）**: 承認済み（`is_approved == True`）かつ `target_match == True`（標的遺伝子のCRISPRデータとも裏付けが一致）
   - **Tier 2（高優先・承認薬）**: 承認済み（`is_approved == True`、特に `pmda_approved` または他がん種適応ありを上位にブースト）
   - **Tier 3（中優先・臨床試験中）**: `Phase 3` または `Phase 2`
   - **Tier 4（探索的）**: `Phase 1` または `Preclinical`

4. **出力ファイル**:
   - 全候補: `results/drug_candidates_all_{subtype}.csv`
   - 承認済み既存薬のみ（Tier 1 & 2）: `results/drug_candidates_approved_{subtype}.csv`

### Step 5: 可視化とレポート生成 (`src/generate_report.py`)
以下の図表とMarkdownレポート（`results/report.md`）を自動生成する。
- **Volcano Plot（薬剤）**: 横軸＝効果量、縦軸＝`-log10(FDR)`。**承認済み薬（Tier 1 & 2）を強調色**でプロットし、上位候補に薬剤名をラベル付け。
- **Volcano Plot（標的遺伝子）** および **サブタイプ別ヒートマップ**。
- **Markdownレポート (`results/report.md`)**:
  1. **エグゼクティブサマリー（承認済み既存薬 Top 20）**: Tier 1 & 2 の薬剤を最上部に表形式で掲載（薬剤名、Tier、FDA/日本承認有無、現在の適応症、標的遺伝子、MOA、`target_match`、効果量、FDR）。
  2. **肉腫特異的標的遺伝子 Top 20**: CRISPR解析の上位候補。
  3. **臨床試験中（Phase 2/3）の有望候補 Top 10**。
  4. 解析対象となった細胞株数（サブタイプ別）と統計条件の明記。

---

## 5. 品質基準・検証ルール
1. **テスト**: `tests/` に小規模なモックデータ（合成CSV）を用いた単体テストを実装し、以下を `pytest` で検証すること。
   - 統計計算・FDR補正・共通必須遺伝子除外ロジック
   - `clinical_phase` の正規化と **Tier 1〜4 の分類・ソート順が仕様通りであること**
   - `drug_approval.py` のAPIオフライン時フォールバック動作
2. **再現性**: 乱数シードや統計閾値、Tier判定条件はすべて `config.yaml` に外出しすること。
3. **透明性**: すべての候補について、p値、FDR、効果量、肉腫群・対照群の平均/中央値、有効サンプル数（n）、承認ステータスを欠かさず出力すること。
4. **完了条件**: プロジェクトの雛形作成、全モジュールの実装、モックデータでの `pytest` 全通過、および `README.md` への実行コマンド記載をもってPhase 1完了とする。