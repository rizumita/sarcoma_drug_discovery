# プロジェクト指示書：肉腫（Sarcoma）創薬標的・承認済み既存薬探索パイプライン（Phase 1 - Clinical Priority Edition）

## 1. 目的・スコープ・限界（Objective, Scope & Limitations）

### 1.1 目的
Broad Institute の公開オミクスデータセット **DepMap** および **PRISM** を用い、ヒト肉腫（軟部肉腫・骨肉腫および主要サブタイプ）に特異的な以下2つの候補を、統計的・再現可能に抽出およびランキングする Python 解析パイプラインを構築する。

1. **肉腫特異的治療標的遺伝子（脆弱性）**: 他のがん種（非肉腫固形がん）に対して選択性が高く、共通必須遺伝子（汎細胞毒性候補）を除外したうえで、肉腫細胞株のノックアウト時に強い致死性を示す遺伝子。※対照群は他のがん細胞株であるため、「正常組織・正常臓器への毒性が低い」とは断定できず、正常臓器毒性は別途評価が必要である。
2. **ドラッグ・リポジショニング候補（承認済み既存薬を最優先）**: FDA または日本（PMDA）で承認・上市されている臨床薬（`Launched` / `Approved`、かつ撤退薬 `Withdrawn` を除外）の中から、肉腫細胞株に対して特異的に高い感受性を示す薬剤を最優先で抽出・ランク付けする。

最終的には、大学病院の専門医やウェット（細胞実験）研究者にそのまま共有でき、日本国内での**特定臨床研究（国内承認済み・適応外）**や**医師主導治験（FDA承認・国内未承認）**の根拠資料として活用できるレポートを自動生成することを目指す。

### 1.2 Phase 1 スコープ外・解析の限界（Limitations）
本パイプラインの解釈・共有時には、以下の限界をレポートへ必ず明記する。

- **正常臓器毒性の未評価**: 対照群は非肉腫固形がん細胞株であり、心筋・骨髄・肝・腎・神経などの正常組織毒性は評価対象外。
- **2D 単剤培養に起因する偽陰性**: 肝 CYP 代謝による活性化を要するプロドラッグ（例：イホスファミド、シクロホスファミド、ダカルバジン等）は PRISM 2D 培養では活性が検出されにくい。
- **腫瘍微小環境・免疫応答・併用療法の非対象**: 免疫チェックポイント阻害薬、血管新生阻害薬（微小環境依存成分）、および併用療法はスコープ外。
- **臨床到達濃度（unbound Cmax）の未自動照合**: スクリーニング濃度（例：Primary screen の 2.5 µM 等）で活性を示しても、臨床で到達可能な遊離血中濃度を大きく上回る場合はオフターゲット効果の可能性があるため、ウェット検証前の薬物動態確認が必須。
- **遺伝子発現量フィルタ（Phase 2 拡張候補）**: 非発現遺伝子の CRISPR 偽陽性を除外するための発現量（`OmicsExpressionProteinCodingGenesTPMLogp1.csv` の TPM 等）フィルタは Phase 1 スコープ外とし、Phase 2 拡張項目として記載する。
- **細胞株背景の交絡**: 細胞増殖速度（倍加時間）、培養形態（`GrowthPattern`: 接着/懸濁）、患者年齢層（小児・AYA系 vs 成人）などの交絡因子は Phase 1 では統計的に調整せず、結果解釈時の注意点として明記する。

---

## 2. 技術スタック・環境・計算性能

- **言語**: Python 3.11+
- **パッケージ管理**: `uv`（`pyproject.toml`、`src`-layout）
- **主要ライブラリ**: `pandas`（大規模 CSV の省メモリ読み込みには dtype 指定・チャンク処理、または必要に応じて `polars` 併用可）, `numpy`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `requests`, `pydantic`, `pyyaml`, `pytest`
- **実行環境・計算性能**: ローカル環境で完結して動作すること。約 18,000 遺伝子 × 複数サブタイプの Welch の t 検定は、Python の愚直なループではなく **NumPy / SciPy によるベクトル化計算（`axis=0`）** を用い、高速かつ省メモリに処理すること。

---

## 3. ディレクトリ構成

```text
sarcoma_drug_discovery/
├── pyproject.toml
├── README.md                  # セットアップ・手動データ配置・CLI実行手順・解析手法
├── config.yaml                # リリース固定、コホート定義、統計閾値、API・ポジコン設定
├── data/
│   ├── raw/                   # ダウンロードしたDepMap/PRISM生データ（.gitignore対象）
│   ├── reference/             # （任意）手動配置する日本承認薬リスト（pmda_approved.csv 等）
│   ├── cache/                 # API照合ローカルキャッシュ（JSON/SQLite、.gitignore対象）
│   └── processed/             # 前処理済みデータ（.gitignore対象）
├── src/
│   └── sarcoma_drug_discovery/
│       ├── __init__.py
│       ├── config.py          # Pydanticによるconfig.yamlスキーマ検証・読込
│       ├── cli.py             # 一括・ステップ別実行CLIエントリーポイント
│       ├── fetch_data.py      # DepMap/PRISMデータの取得・検証・手動配置案内
│       ├── preprocess.py      # コホート分類・重複処理・欠損値処理・PRISM集約
│       ├── analyze_targets.py # CRISPRデータを用いた肉腫特異的標的遺伝子探索
│       ├── analyze_drugs.py   # PRISMデータを用いた薬剤探索・target_match・Tier分類
│       ├── drug_approval.py   # FDA/PMDA承認ステータス照合（ローカル参照・API・キャッシュ）
│       └── generate_report.py # 図表生成・report.md・run_metadata.json出力
├── results/                   # 出力CSV、プロットPNG、report.md、run_metadata.json
└── tests/                     # 単体テスト（境界値・異常系含む）およびモックE2E統合テスト
```

---

## 4. 設定ファイル（`config.yaml`）と参照データスキーマ

再現性確保のため、リリースバージョン・閾値・対象コホート・API 設定・ポジティブコントロールはすべて `config.yaml` に外出しし、`src/sarcoma_drug_discovery/config.py` の Pydantic モデルで厳密にバリデーションする。

### 4.1 `config.yaml` の主要設定項目

```yaml
random_seed: 42

data:
  depmap_release: "DepMap Public 24Q4"     # 任意の安定リリースに固定
  prism_release: "PRISM Repurposing Public 24Q2"
  files:
    model:
      filename: "Model.csv"
      url: "https://..."                   # Figshare等の固定URL（未設定・変更時は手動配置案内）
      required_columns: ["ModelID", "OncotreeLineage", "OncotreePrimaryDisease", "OncotreeSubtype"]
      sha256: null                         # 任意
    crispr_effect:
      filename: "CRISPRGeneEffect.csv"
      url: "https://..."
      sha256: null
    common_essentials:
      filename: "CRISPRInferredCommonEssentials.csv"
      url: "https://..."
      sha256: null
    prism_matrix:
      filename: "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv"
      url: "https://..."
      matrix_orientation: "features_x_models"  # "features_x_models" または "models_x_features"
      id_column: "ModelID"                     # "ModelID" または "depmap_id" 等
      sha256: null
    prism_meta:
      filename: "Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv"
      url: "https://..."
      required_columns: ["broad_id", "name", "moa", "target"]
      sha256: null
    prism_secondary:                       # 任意（補助情報としてAUC/IC50を併記する場合）
      filename: null
      url: null
      sha256: null

cohort:
  sarcoma_lineages: ["Soft Tissue", "Bone"]
  exclude_primary_diseases: ["Non-Cancerous"]  # 非がん株・解析対象外疾患
  exclude_model_types: []                      # 必要に応じ DepmapModelType フィルタ
  control_exclude_lineages:
    - "Soft Tissue"
    - "Bone"
    - "Myeloid"
    - "Lymphoid"
    - "Fibroblast"
    - "Normal"
    - "Other"
  # 原則 OncotreePrimaryDisease 単位でグルーピングし、細分化したい疾患のみ Subtype 指定
  subtype_split_diseases: []
  min_samples_sarcoma: 5
  min_samples_control: 20
  deduplicate_by_patient: false            # true の場合は同一PatientIDから代表株1株のみ採用

statistics:
  primary_test: "welch_t"
  fdr_method: "fdr_bh"
  fdr_threshold: 0.05
  api_lookup_fdr_threshold: 0.1
  exploratory_p_threshold: 0.05
  effect_size_method: "welch_cohens_d"     # (mean_s - mean_c) / sqrt((var_s + var_c) / 2)
  crispr:
    sarcoma_mean_max: -0.5                 # 優先標的: 肉腫群平均 < -0.5
    control_mean_min: -0.3                 # 優先標的: 対照群平均 >= -0.3
    mean_diff_max: -0.2                    # 優先標的: mean_diff <= -0.2
    dependent_score_threshold: -0.5        # fraction_dependent / n_dependent 判定基準
    min_dependent_lines: 2                 # 外れ値1株による偽陽性抑制
  prism:
    mean_diff_max: -0.5                    # 有意感受性の最小効果量（Primary log2FC 想定。AUC使用時は別途調整）
    control_median_min: -1.5               # 汎毒性除外: 対照群中央値がこれ未満は is_pan_toxic = True

approval:
  reference_csv: "data/reference/pmda_approved.csv"
  enable_chembl_api: true
  enable_kegg_api: false                   # KEGG REST API は学術利用（非商用）限定のため既定 false
  api_timeout_seconds: 10
  api_rate_limit_sleep_seconds: 0.2
  cache_path: "data/cache/drug_approval_cache.json"
  cache_ttl_days: 30
  non_systemic_keywords:
    - "topical"
    - "ophthalmic"
    - "antiseptic"
    - "disinfectant"
    - "dental"

positive_controls:
  # 2D培養での活性評価対象となる既知の肉腫標準薬（プロドラッグは限界としてレポート注記）
  known_sarcoma_drugs:
    - "doxorubicin"
    - "pazopanib"
    - "trabectedin"
    - "eribulin"
    - "gemcitabine"
    - "docetaxel"
  # 既知のサブタイプ特異的ドライバー／依存遺伝子（表示確認用）
  known_drivers_by_subtype:
    ewing_sarcoma: ["FLI1", "EWSR1"]
    rhabdomyosarcoma: ["MYOD1", "PAX3", "FOXO1"]
    liposarcoma: ["MDM2", "CDK4"]
```

### 4.2 ローカル参照データ `data/reference/pmda_approved.csv`（任意配置）の推奨スキーマ
ChEMBL API は日本の PMDA 承認ステータスを直接保持しないため、厚労省・PMDA の公開データ等から作成したローカル CSV を配置することで日本承認情報を正確に付与できる。

| カラム名 | 型 | 必須 | 説明 |
| :--- | :--- | :---: | :--- |
| `drug_name` | str | ○ | 一般名（小文字正規化・照合フォールバック用） |
| `inchikey` | str | △ | 構造識別子（最優先照合キー） |
| `pmda_approved` | bool | ○ | 日本国内での薬事承認有無 |
| `approved_indications` | str | △ | 国内承認適応症 |
| `is_oncology` | bool | △ | 他がん種適応の有無（Tier 2a 判定に使用） |
| `is_sarcoma_approved` | bool | △ | 肉腫適応の有無（`known_sarcoma_standard` 判定に使用） |
| `route` | str | △ | 投与経路（経口/静注/外用等。非全身性警告の判定補助） |

---

## 5. 実装要件（ステップ別）

### Step 1: データ取得 (`src/sarcoma_drug_discovery/fetch_data.py`)
`config.yaml` でピン留めされたリリースの以下ファイルを `data/raw/` へ取得・検証する。

- `Model.csv`: 細胞株メタデータ（`ModelID`, `PatientID`, `OncotreeLineage`, `OncotreePrimaryDisease`, `OncotreeSubtype`, `GrowthPattern` 等）
- `CRISPRGeneEffect.csv`: 全遺伝子 CRISPR ノックアウト効果（Chronos スコア）
- `CRISPRInferredCommonEssentials.csv`: 共通必須遺伝子リスト（汎細胞毒性除外用）
- PRISM Primary screen データ行列（log2 fold-change）および化合物メタデータ（`broad_id`/`IDs`, 薬剤名/`Drug.Name`, `moa`/`MOA`, `target`/`repurposing_target`）
- （任意）Broad Drug Repurposing Hub 補助テーブル（`repurposing_drugs_*.txt`, `repurposing_samples_*.txt`）：PRISM 24Q2 に含まれない `clinical_phase` / `indication` / `InChIKey` / `smiles` を補完する
- （任意）PRISM Secondary screen（用量反応 AUC / IC50：`secondary-screen-dose-response-curve-parameters.csv`）— Phase 2 拡張 `analyze_secondary.py`（`--steps secondary`）により、`MTS010` 優先重複排除・`passed_str_profiling` フィルタ・上限濃度 `10 µM` 右側打ち切りで Primary 候補を直交バリデーションする。

要件:
1. **ストリーミング＋アトミック保存**: 一時ファイル（`.part`）へストリーミングダウンロードし、完了・サイズ検証（および `sha256` 指定時はハッシュ検証）後にリネームする。
2. **既存ファイルスキップ**: すでに検証済みのファイルが存在する場合は再ダウンロードしない（`--force` オプションで再取得可）。
3. **スキーマ・行列向き検証**: 必須カラムの存在確認と、PRISM 行列の転置有無・ID カラム名（`ModelID` vs `depmap_id`）を検証する。
4. **フォールバック案内**: URL 変更・ネットワーク制限・アクセスエラー時は、期待する配置先パス・ファイル名・ダウンロード元の案内を明確なエラーメッセージとして表示し、手動配置済みファイルの検証のみで続行できるようにする。

### Step 2: 前処理・コホート分類・PRISM 集約 (`src/sarcoma_drug_discovery/preprocess.py`)
1. **肉腫群（Sarcoma）と対照群（Control）の抽出**:
   - 肉腫群: `OncotreeLineage` が `cohort.sarcoma_lineages`（`["Soft Tissue", "Bone"]`）に含まれ、かつ `exclude_primary_diseases`（`"Non-Cancerous"` 等）および `exclude_model_types` に該当しない細胞株。
   - 対照群: `OncotreeLineage` が `cohort.control_exclude_lineages`（肉腫系・血液がん `Myeloid`/`Lymphoid`・`Fibroblast`/`Normal`/`Other` 等）に該当せず、かつ非がん株を除いた**非肉腫固形がん細胞株**。
2. **重複のないサブタイプ分類と slug 化**:
   - 肉腫全体（`pan_sarcoma`）を必ず解析対象に含める。
   - 各サブタイプは原則 `OncotreePrimaryDisease` 単位でグループ化し、親子関係による二重解析を避ける。`cohort.subtype_split_diseases` に明示指定された疾患のみ `OncotreeSubtype` で細分化する（欠損・`NOS` は親疾患または除外ルールをログに記録）。
   - 出力ファイル名に使う `subtype_slug` は、小文字化・英数字以外をアンダースコア `_` へ置換・連続 `_` 縮約・前後 `_` 除去した文字列とする（例: `"Soft Tissue Sarcoma, NOS"` → `soft_tissue_sarcoma_nos`）。
3. **同一患者由来モデルの重複処理**:
   - `PatientID` が重複している細胞株を検出してログおよびメタデータへ記録する。`cohort.deduplicate_by_patient == true` の場合は決定的なルール（例：欠損率が最小、`ModelID` 昇順）で代表株 1 株を選定する。
4. **モダリティ別のサンプル数フィルタ**:
   - CRISPR と PRISM で測定カバレッジが異なるため、`n >= cohort.min_samples_sarcoma`（デフォルト `n >= 5`）の判定は **モダリティごとに独立** して行う。
5. **PRISM 重複化合物の集約**:
   - 同一化合物（正規化薬剤名、または 13 文字 `broad_id` コア ID）が複数バッチ・複数スクリーン・複数濃度・塩違いで重複出現する場合、多重検定の分母膨張と Top 20 重複を防ぐため、細胞株ごとの中央値で **1 化合物 1 エントリ** に集約し、集約前後の件数をログに残す。
   - Broad Repurposing Hub 補助ファイル配置時は、`broad_id` 完全一致 → 13 文字コア ID → 正規化一般名で `clinical_phase` / `indication` / `InChIKey` / `smiles` の欠損値を補完する（既存非空値は上書きしない）。
6. **欠損値処理（Pairwise Complete）**:
   - 欠損値（`NaN`）は補完せず、特徴量（遺伝子/薬剤）ごとの有効サンプル数（pairwise complete）を算出し、`n_sarcoma < min_samples_sarcoma` または `n_control < min_samples_control` の特徴量は **検定および FDR 計算前** に除外する。
7. 処理済みデータおよびコホートサマリー（各モダリティのサブタイプ別株数・除外件数）を `data/processed/` に保存する。

### Step 3: 標的遺伝子探索 (`src/sarcoma_drug_discovery/analyze_targets.py`)
肉腫全体（`pan_sarcoma`）および有効な各サブタイプについて、**対照群は常に非肉腫固形がん**として以下を独立に実行する。

1. **遺伝子名パースと共通必須遺伝子の事前除外**:
   - `CRISPRGeneEffect.csv` の列名 `"SYMBOL (ENTREZ_ID)"` 形式から HGNC シンボルを抽出・大文字正規化する（`entrez_id` も保持）。
   - `CRISPRInferredCommonEssentials.csv` に含まれる遺伝子は **FDR 計算前に除外** し、除外件数を記録する。
2. **群間比較（ベクトル化）と多重検定補正**:
   - **主検定**: NumPy / SciPy でベクトル化した **Welch の t 検定**（`equal_var=False`, `nan_policy="omit"`）＋ **Benjamini-Hochberg 法による FDR（`fdr`）**。
   - **補助検定**: ノンパラメトリック頑健性確認として **Mann-Whitney U 検定**（`mwu_p`, `mwu_fdr`）を併記する。
   - 全株同値（分散 0）など退化した列ではゼロ除算を起こさず安全に処理（`cohens_d = NaN` 等）する。
3. **効果量の符号規約と外れ値・不均一性指標**:
   - Chronos スコアは負が大きいほど強い致死性を示すため、**`mean_diff = mean(sarcoma) - mean(control)`** および **`median_diff = median(sarcoma) - median(control)`** は **負方向が肉腫特異的脆弱性**。
   - Cohen's d は不均衡標本（肉腫少数 vs 対照多数）に配慮し、Welch 型 **`(mean_s - mean_c) / sqrt((var_s + var_c) / 2)`** を採用する。
   - 少数株での外れ値偽陽性検知と層別化候補発見のため、**`n_dependent`**（肉腫群でスコア `< dependent_score_threshold` の株数）および **`fraction_dependent`**（`n_dependent / n_sarcoma`）を算出する。
4. **優先標的フラグと出力**:
   - 検定対象となった**全遺伝子**を `results/target_genes_{subtype_slug}.csv` に保存する（ハードフィルタで消さず、透過性を保つ）。
   - 以下すべてを満たす遺伝子に **`is_priority_target = True`** を付与する（`target_match` の参照対象）：
     - `fdr < statistics.fdr_threshold`
     - `mean_diff <= statistics.crispr.mean_diff_max`（既定 `-0.2`）
     - `sarcoma_mean < statistics.crispr.sarcoma_mean_max`（既定 `-0.5`）
     - `control_mean >= statistics.crispr.control_mean_min`（既定 `-0.3`）
     - `median_diff < 0`
     - `n_dependent >= statistics.crispr.min_dependent_lines`（既定 `2`）

### Step 4: 承認済み既存薬を最優先した薬剤探索 (`src/sarcoma_drug_discovery/analyze_drugs.py`, `drug_approval.py`)

PRISM 薬剤感受性データに対し Step 3 と同一の統計手法・符号規約（**主検定＝Welch t 検定＋BH-FDR、補助検定＝Mann-Whitney U、負の `mean_diff` が高感受性**）を適用したうえで、**承認ステータス照合を Tier 判定の前に実行**し、臨床転用の実現可能性に基づく優先順位付けを行う。

1. **汎毒性フィルタ**:
   - 対照群中央値が `statistics.prism.control_median_min` 未満の非特異的毒性化合物には `is_pan_toxic = True` を付与し、優先候補・承認薬 Tier から除外する。

2. **化合物メタデータ結合と `target_match`（方向性・選択性付き）**:
   - 一般名（`drug_name`）、`broad_id`、既知標的（`target`）、作用機序（`moa`）、適応症（`indication`）、臨床開発フェーズ（`clinical_phase`）を結合する。
   - PRISM の `target`（例: `"CDK4, CDK6"`）をカンマ等で分割・大文字正規化し、Step 3 の `is_priority_target == True` 集合と照合する。
   - **MoA 方向性チェック**: CRISPR ノックアウトは機能喪失（LoF）であるため、`moa` が `inhibitor` / `antagonist` / `degrader` / `blocker` 等の阻害系であれば `moa_direction_compatible = True`、`agonist` / `activator` / `opener` 等の作動系のみであれば `moa_direction_compatible = False`（Tier 1 対象外）とする。不明な場合は保守的にフラグ値を保持し注記する。
   - **マルチ標的バイアス対策**: `target_match`（bool）に加え、**`matched_targets`**（一致した遺伝子リスト）および **`n_targets`**（薬剤の総標的遺伝子数）を必ず出力する。

3. **FDA / 日本（PMDA）承認ステータスの照合 (`src/sarcoma_drug_discovery/drug_approval.py`)**:
   - `clinical_phase` を正規化し、`Withdrawn`（市場撤退）を含む薬剤は **`is_withdrawn = True`** として承認済み Tier から厳格に除外する。
   - 上位候補（`fdr < statistics.api_lookup_fdr_threshold` または `p_value < exploratory_p_threshold` かつ肉腫感受性方向）について、以下の優先順位で照合する：
     1. 照合キー優先順: **`InChIKey` → `SMILES` → 塩（HCl, mesylate 等）を除去した正規化一般名**。
     2. 照合ソース優先順: **ローカル参照 CSV（`data/reference/pmda_approved.csv`） → ChEMBL API → KEGG DRUG API（`enable_kegg_api: true` の場合のみ。学術利用限定に留意）**。
   - **最新承認薬の昇格ルール**: PRISM メタデータが `Phase 2` / `Phase 3` のままでも、API またはローカル参照で `fda_approved == True` または `pmda_approved == True` が確認され、かつ `not is_withdrawn` であれば **`is_approved = True` へ昇格** させる（元の `clinical_phase_raw` と昇格根拠 `approval_source` を必ず保持）。
   - **非全身性・外用薬警告**: 投与経路・適応症・作用機序に `non_systemic_keywords`（`topical`, `ophthalmic`, `antiseptic` 等）が含まれる場合は **`is_topical_or_non_systemic = True`** を付与する。
   - **キャッシュ・オフライン耐性**: ローカルキャッシュ（`data/cache/drug_approval_cache.json` 等）に **`fetched_at`**（ISO 8601）と照合ソースを保存し、`cache_ttl_days` 内の再利用とレート制限スリープを実装する。オフライン・API タイムアウト・HTTP エラー時は **`clinical_phase` 正規化結果＋ローカル参照 CSV のみ** で安全にフォールバックし、パイプラインを停止させない。
   - **臨床転用区分（`clinical_repurposing_status`）と三値ステータス**:
     - `fda_status` / `pmda_status` は `"approved"` / `"not_approved"` / `"unchecked"` の三値で管理し、レポートでは `○` / `×` / `未照合` を明確に区別する。
     - `known_sarcoma_standard`: 既知の肉腫承認薬（`is_sarcoma_approved` または `positive_controls.known_sarcoma_drugs` 一致）
     - `jp_approved_offlabel`: 日本国内承認済み・肉腫適応外（**特定臨床研究の直接候補**）
     - `fda_approved_jp_unapproved`: FDA 承認済み・日本未承認確認済み（**ドラッグ・ロス／医師主導治験候補**）
     - `fda_approved_jp_unchecked`: FDA 承認済み・PMDA 未照合（`pmda_approved.csv` 未配置等）
     - `approved_other_or_unknown`: 上記以外の承認薬（FDA/PMDA 照合未確認等）
     - `not_approved`: 未承認（Phase 1〜3 / Preclinical）

4. **臨床転用優先度（Tier 分類）と決定的ソート順**:
   統計的有意性とフィルタ（`fdr < fdr_threshold`, `mean_diff <= statistics.prism.mean_diff_max`, `median_diff < 0`, `not is_pan_toxic`, `not is_withdrawn`）を満たす薬剤を以下の Tier に分類する。
   - **Tier 1（最優先・即戦力）**: `is_approved == True` ∧ `target_match == True` ∧ `moa_direction_compatible == True`
   - **Tier 2a（高優先・国内/がん種承認薬）**: `is_approved == True` ∧（`pmda_approved == True` ∨ 他がん種適応あり `is_oncology == True`）
   - **Tier 2b（高優先・その他承認薬）**: `is_approved == True`（Tier 1 / 2a 以外）
   - **Tier 3（中優先・臨床試験中）**: 未承認かつ `Phase 3` または `Phase 2`
   - **Tier 4（探索的）**: 未承認かつ `Phase 1` または `Preclinical`

   **決定的ソート順（全出力で再現性を保証）**:
   1. `tier` 昇順（`Tier 1` → `Tier 2a` → `Tier 2b` → `Tier 3` → `Tier 4`）
   2. `is_topical_or_non_systemic` 昇順（`False` 優先）
   3. 複合ランキングスコア `rank_score = abs(cohens_d) * -log10(max(fdr, 1e-300))` 降順
   4. `fdr` 昇順
   5. `mean_diff` 昇順（より負が大きいものを上位）
   6. `drug_name` 昇順

5. **0 件時のフォールバックと出力ファイル**:
   - 全候補（非有意・除外フラグ付き含む）: `results/drug_candidates_all_{subtype_slug}.csv`
   - 承認済み既存薬のみ（Tier 1, 2a, 2b）: `results/drug_candidates_approved_{subtype_slug}.csv`
   - 希少サブタイプ等で有意承認薬が **0 件** の場合でも、ヘッダ付き空 CSV を正常出力し、レポート表示用に名目 `p_value < exploratory_p_threshold` かつ `mean_diff < 0`・`not is_pan_toxic`・`not is_withdrawn`・`is_approved` の**探索的参考候補（FDR 未達と明記）**を抽出可能とする。

### Step 5: 可視化・レポート生成・監査証跡 (`src/sarcoma_drug_discovery/generate_report.py`)
以下の図表、`results/report.md`、および `results/run_metadata.json` を自動生成する。

1. **可視化（PNG、有意 0 件でも例外を出さず安全描画）**:
   - **Volcano Plot（薬剤）**: 横軸＝効果量（`mean_diff`）、縦軸＝`-log10(max(fdr, 1e-300))`（`FDR == 0` クリップ）。**Tier 1 / 2a / 2b 承認済み薬を強調色**でプロットし、上位候補に薬剤名をラベル付け。
   - **Volcano Plot（標的遺伝子）**: 横軸＝`mean_diff`、縦軸＝`-log10(max(fdr, 1e-300))`。`is_priority_target` を強調表示し上位遺伝子をラベル付け。
   - **サブタイプ別ヒートマップ（2種）**:
     - 行＝`pan_sarcoma` 等の上位標的遺伝子 Top N、列＝`pan_sarcoma` および各サブタイプ、値＝`mean_diff`
     - 行＝上位承認済み薬剤 Top N、列＝`pan_sarcoma` および各サブタイプ、値＝`mean_diff`

2. **Markdown レポート (`results/report.md`)**:
   肉腫全体（`pan_sarcoma`）のサマリーを最上部に配置し、サブタイプ別ハイライトを後続セクションで展開する。
   1. **エグゼクティブサマリー（承認済み既存薬 Top 20）**: Tier 1 / 2a / 2b の薬剤を表形式で掲載（薬剤名、Tier、`clinical_repurposing_status`、FDA/PMDA承認有無、現在の適応症、標的遺伝子、`matched_targets`、`n_targets`、MOA、`moa_direction_compatible`、外用/非全身性警告、`mean_diff`、Cohen's d、`fdr`）。0 件時は空である旨を明記したうえで探索的参考候補（名目 `p` 値・FDR未達注意書き付き）を別表掲載。
   2. **ポジティブコントロール妥当性確認**: `config.yaml` に登録された既知の肉腫標準薬・サブタイプドライバー遺伝子が統計結果でどの順位・効果量・FDR で検出されたかを表示（プロドラッグ偽陰性等の注記含む）。
   3. **肉腫特異的標的遺伝子 Top 20**: CRISPR 上位候補（`sarcoma_mean`, `control_mean`, `mean_diff`, `median_diff`, Cohen's d, `fdr`, `mwu_fdr`, `n_dependent`, `fraction_dependent`, `is_priority_target`）。
   4. **臨床試験中（Phase 2/3）有望候補 Top 10**（Tier 3）。
   5. **サブタイプ別ハイライト・サンプル数・統計条件**: CRISPR / PRISM 別の有効株数、`PatientID` 重複有無、共通必須遺伝子除外数、PRISM 重複集約前後件数、統計閾値、交絡因子（増殖速度・培養形態・年齢層）の注記。
   6. **解析の限界（Limitations）と Phase 2 推奨事項**: セクション 1.2 の内容、および発現量（TPM）フィルタ・Secondary screen IC50 vs 臨床 unbound Cmax 照合の推奨。
   7. **データソース・ライセンス・引用情報**: 使用した DepMap / PRISM リリース名、API 照合日、KEGG 利用時は学術利用制限の注記、正式な Citation。

3. **監査証跡 (`results/run_metadata.json`)**:
   - 実行日時（ISO 8601）、`config.yaml` の完全スナップショット、入力ファイル名および SHA-256、除外件数（非がん株・共通必須遺伝子・汎毒性・撤退薬等）、Python および主要ライブラリのバージョンを記録する。

---

## 6. 品質基準・検証ルール

1. **テスト (`tests/`)**: 合成モックデータを用い、`pytest` で以下をすべて検証すること。
   - **単体テスト（正常系）**:
     - 統計計算（Welch t 検定ベクトル化、Mann-Whitney U、BH-FDR、Welch 型 Cohen's d、符号規約）
     - `CRISPRInferredCommonEssentials` の FDR 計算前除外
     - PRISM 重複化合物の中央値集約と汎毒性フラグ判定
     - `target_match`（遺伝子名正規化・`matched_targets`・`n_targets`）と MoA 方向性チェック（agonist 除外）
     - `clinical_phase` 正規化、`Withdrawn` 厳格除外、API/ローカル参照による最新承認昇格、`clinical_repurposing_status` 判定
     - **Tier 1 / 2a / 2b / 3 / 4 の分類と決定的ソート順**
     - `drug_approval.py` のキャッシュ TTL 再利用および API オフライン/エラー時フォールバック
   - **異常系・境界値テスト**:
     - 有意候補 **0 件** でも CSV・プロット・レポート生成がエラーなく完了すること
     - 分散 0（全株同値）や全 `NaN` の遺伝子/薬剤列でゼロ除算・例外にならないこと
     - `ModelID` / 遺伝子名の部分一致による誤結合が起きないこと
     - `FDR == 0` が `-log10` 計算で `inf` にならないこと
   - **モック E2E 統合テスト**:
     - `cli.py`（またはパイプライン関数）経由で Step 2〜5 を一気通貫実行し、CSV・PNG・`report.md`・`run_metadata.json` 一式が生成され、期待スキーマを満たすこと。

2. **再現性**: 乱数シード、リリース固定情報、コホート定義、統計閾値、Tier 判定条件、ポジティブコントロールはすべて `config.yaml` に外出しし、出力は決定的ソート順とする。

3. **透明性**: すべての候補 CSV に、p値（`p_value`, `mwu_p`）、FDR（`fdr`, `mwu_fdr`）、効果量（`mean_diff`, `median_diff`, `cohens_d`）、肉腫群・対照群の平均/中央値、有効サンプル数（`n_sarcoma`, `n_control`）、承認ステータス・照合ソースを欠かさず出力すること。

4. **完了条件（Phase 1）**: `src`-layout の雛形作成、`cli.py` を含む全モジュールの実装、上記単体・境界値・モック E2E テストの `pytest` 全通過、および `README.md` へのセットアップ・手動データ配置・CLI 実行コマンド記載をもって Phase 1 完了とする。

---

## 7. Phase 2 拡張（実装済み）

### Step 4c: PRISM Secondary Screen（8点用量反応曲線 AUC / IC50）検証 (`src/sarcoma_drug_discovery/analyze_secondary.py`)
- PRISM Repurposing 19Q4 Secondary (`secondary-screen-dose-response-curve-parameters.csv`) を統合し、`MTS010` 優先・STR 失敗除外・AUC クリップ `[0.0, 1.5]`・IC50 左右打ち切り `[0.00061, 10.0] µM`・`R² >= 0.3` による直交検証を実施する。
- CLI ステップ: `--steps secondary`

### Step 4d: DepMap mRNA 発現検証 & バイオマーカー層別化 (`src/sarcoma_drug_discovery/analyze_biomarkers.py`)
- **発現検証（Part A）**: DepMap 24Q4 `OmicsExpressionProteinCodingGenesTPMLogp1.csv`（`log2(TPM+1)`）を用い、`target_genes_{slug}.csv` に `expr_sarcoma_median_log2tpm`, `expr_frac_expressed`, `expr_mean_diff_log2tpm`, `expr_fdr`, `is_expressed_in_sarcoma`, `expr_validation_status`, `is_validated_priority_target` を冪等に付与し、非発現の CRISPR 偽陽性を識別する。
- **遺伝子変異／コピー数バイオマーカー層別化（Part B1）**: `OmicsSomaticMutationsMatrixDamaging.csv`, `OmicsSomaticMutationsMatrixHotspot.csv`, `OmicsAbsoluteCNGene.csv` の複合判定（欠損株は陰性誤分類せず `NaN` 除外）により、`TP53`, `RB1`, `CDKN2A`, `ATRX`, `MDM2`, `CDK4`, `MYC` 等のバイオマーカーで臨床薬感受性を層別化し、`results/biomarker_genetic_drug_stratification.csv` に出力する。
- **連続発現バイオマーカー相関（Part B2）**: `SLFN11`, `MGMT`, `MDM2`, `CDK4`, `BCL2`, `GPX4`, `SLC7A11`, `MYC` の mRNA 発現と臨床薬感受性（PRISM Primary）の Spearman/Pearson 相関・中央値分割差を算出し、`results/biomarker_expression_drug_correlations.csv` に出力する。
- **サブタイプ交絡調整**: `OncotreePrimaryDisease` を固定効果とする Frisch-Waugh-Lovell OLS（`subtype_adj_beta`, `subtype_adj_p`）を全バイオマーカー検定に併記する。
- CLI ステップ: `--steps biomarkers`
- 監査ログ・可視化: `data/processed/biomarker_audit.json`, `results/biomarker_summary.png`

### Step 4e: 臨床 PK（unbound Cmax）照合と PK 実現性評価 (`src/sarcoma_drug_discovery/build_pk_reference.py`, `src/sarcoma_drug_discovery/analyze_pk.py`)
- `sarcoma-build-pk-ref` により Liston & Davis (*Clin Cancer Res* 2017, `PMC5511563`) Table 1/2/4 および FDA 添付文書・Phase 1 臨床 PK 補完から `data/reference/clinical_pk_cmax.csv` を生成する。
- `pk_unbound_cmax_uM / sec_ic50_sarcoma_median_uM` 比で **Reachable (>=1x)** / **Borderline (0.25-1x)** / **Unlikely (<0.25x)** を判定し、PPB 下限表記（`>99%` 等）は `Upper Bound`、右打ち切り `IC50 > 10 µM` は `Inactive in Secondary (>10 uM)` として保守的に保護する。
- CLI ステップ: `--steps pk`
- 監査ログ・可視化: `data/processed/pk_audit.json`, `results/pk_feasibility_scatter.png`

### Step 4f: 交絡因子調整・感度分析 (`src/sarcoma_drug_discovery/analyze_confounders.py`)
- 不均一分散に頑健なベクトル化 HC3 OLS により、**技術補正モデル（`GrowthPattern` + 20遺伝子増殖スコア）**・**全補正モデル（`+ AgeCategory + Sex`）**・接着株限定 Welch t 検定を実行する。
- 全 CRISPR 標的および全 PRISM 薬剤 CSV に `tech_adj_p`, `full_adj_p`, `adherent_mean_diff`, `confounder_status`（`Robust (Full-Adj)` / `Tech-Robust / Age-Shared` / `Confounded (Growth/Prolif)`）を冪等付与する。
- CLI ステップ: `--steps confounders`
- 監査ログ: `data/processed/confounder_audit.json`

### Step 4g: 融合遺伝子カタログ・妥当性検証 & FP-RMS vs FN-RMS 層別化 (`src/sarcoma_drug_discovery/analyze_fusions.py`)
- DepMap 24Q4 `OmicsFusionFiltered.csv`（Figshare `51065693`）を統合し、既知の肉腫定義的融合（`EWSR1/FUS::ETS`, `PAX3::FOXO1`, `PAX7::FOXO1`, `SS18::SSX`, `FUS/EWSR1::DDIT3`, `CIC::DUX4` 等、相互転座含む）を照合・検証する。
- RNA-seq 未測定株（`OmicsFusionFiltered.csv` および `OmicsExpressionProteinCodingGenesTPMLogp1.csv` の双方に非収載）は `RNA-seq Unmeasured` として保護し、`FN-RMS` に誤分類しない。
- 重複除去済み RMS コホートを **FP-RMS** vs **FN-RMS** に層別化し、CRISPR / PRISM 差次比較を出力する（`GPX4` 等の Common Essential 注目遺伝子は非 CE の FDR 分母を汚染せず別枠出力）。
- CLI ステップ: `--steps fusions`
- 出力・可視化: `results/fusion_cell_line_catalog.csv`, `results/fusion_rms_crispr_comparison.csv`, `results/fusion_rms_prism_comparison.csv`, `data/processed/fusion_audit.json`, `results/fusion_rms_stratification.png`

### Step 4h: キュレーション済み経路エンリッチメント & セレノシステイン / GPX4 深掘り (`src/sarcoma_drug_discovery/analyze_pathways.py`)
- 12 種の肉腫脆弱性経路について全遺伝子（incl-CE）・非 Common Essential（non-CE）の両観点で片側 MWU / Fisher ORA および HC3 交絡補正済み経路スコア検定を実行する。
- `GPX4*`（DepMap Common Essential 除外ギャップ）を含むセレノシステイン生合成・チオレドキシン・Fe-S クラスター・フェロトーシス・メバロン酸・EMT 遺伝子群のサブタイプ横断テーブルを出力する。
- レドックス／フェロトーシス／スタチン系薬剤の PRISM 監査（非収載の直接 GPX4 阻害ツール化合物 `RSL3`, `ML210`, `ML162`, `FIN56` も明示）および `seleno_core_score` との発現・臨床薬剤カップリング相関を算出する。
- CLI ステップ: `--steps pathways`
- 出力・可視化: `results/pathway_enrichment_crispr.csv`, `results/pathway_selenocysteine_genes.csv`, `results/pathway_redox_drugs.csv`, `results/pathway_seleno_drug_correlations.csv`, `data/processed/pathway_audit.json`, `results/pathway_selenocysteine_heatmap.png`

### Step 4i: 臨床1ページ薬剤ドシエ自動生成 (`src/sarcoma_drug_discovery/generate_dossiers.py`)
- Primary 承認薬（PK Reachable/Borderline）、Secondary FDR 検証薬（PK Reachable/Borderline）、バイオマーカー FDR 有意薬、および `dossiers.include_drugs` から上位候補を決定的に選定・重複排除する。
- 各候補につき 4 パネル構成の1ページ視覚ドシエ（サブタイプ別 Primary 分布、PRISM Secondary 4PL 用量反応曲線＋ヒト遊離 Cmax、バイオマーカー層別化／`SLFN11` 発現相関／HC3 交絡感度、臨床スコアカード）と Markdown サマリー、一覧 `index.md` を生成する。
- CLI ステップ: `--steps dossiers`
- 出力: `results/dossiers/index.md`, `results/dossiers/dossier_{slug}.md`, `results/dossiers/dossier_{slug}.png`, `data/processed/dossier_audit.json`


