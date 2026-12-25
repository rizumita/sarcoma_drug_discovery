# 肉腫（Sarcoma）公開オミクス統合解析パイプライン — 研究概要（A4 1枚サマリー）

> **位置づけ・免責**: 本資料は公開 2D がん細胞株データセットに基づく**研究用仮説生成**の解析結果です。医療助言・診療推奨ではなく、臨床効果や正常臓器安全性を示すものではありません。治療判断への利用はできません。

## 1. 概要・再現性

| 項目 | 内容 |
| :--- | :--- |
| **データ基盤** | DepMap Public 24Q4（CRISPR / 発現 / 変異・CN / 融合遺伝子）、PRISM Repurposing Public 24Q2（6,533化合物）、PRISM Secondary 19Q4（8点用量反応曲線）、**CTRP v2**（ORCESTRA / Zenodo `3905470`）、**GDSC1/GDSC2**（Release 8.5）、**TCGA-SARC PanCancer Atlas 2018**（cBioPortal REST API、`n = 251` 成人軟部肉腫）、臨床遊離 `Cmax`（Liston & Davis *Clin Cancer Res* 2017 `PMC5511563` + FDA 添付文書）、PMDA/FDA 承認情報 |
| **コホート** | 患者重複除去後 — **CRISPR**: 肉腫 `n = 82` vs 非肉腫固形がん `n = 898` ／ **PRISM**: 肉腫 `n = 51` vs 対照 `n = 713` ／ **CTRP v2**: 肉腫 `n = 29`（非PRISM独立 `n = 5`） ／ **GDSC2**: 肉腫 `n = 56`（非PRISM独立 `n = 31`） ／ **TCGA-SARC**: 成人軟部肉腫 `n = 251`（Desmoid 2例除外） |
| **統計・交絡管理** | Welch の t 検定 + BH-FDR（補助 MWU）、培養形態（`GrowthPattern`）・発現ベース増殖スコア・年齢層・性別を調整した **HC3 ロバスト OLS**、mRNA 発現検証、遺伝子/発現バイオマーカー層別化、多変量 Cox PH（年齢・性別・サブタイプ＋TME調整、Schoenfeld 比例ハザード検証） |
| **ソフトウェア品質** | Python 完全再現可能パイプライン（`pytest` 自動テスト **106 件通過**、MIT License） |
| **リポジトリ** | `https://github.com/rizumita/sarcoma_drug_discovery`（公開済み） |

## 2. 妥当性確認（陽性対照の再現と Secondary 検証基準の厳密区分）

- **既知ドライバー標的**: `FLI1`（Ewing 肉腫 **3位 / 16,393**, `mean_diff = -0.958`, `FDR = 7.12e-5`）、`PAX3` / `FOXO1`（FP-RMS で顕著に高依存: `PAX3 p = 0.004`, `FOXO1 p = 1.24e-4`）。
- **Primary と Secondary の細胞株重複（重要な前提）**: Ewing 肉腫の Secondary 測定株は **`MELPHALAN`・`TRIFLURIDINE`・`TALAZOPARIB`・`NIRAPARIB`・`TOPOTECAN`・`VORELOXIN` で 5/5（100%）、`METHOTREXATE` で 3/3（100%）が Primary と重複**しています（`pan_sarcoma` でも `METHOTREXATE` 8/8、`TRIFLURIDINE` 16/16、`MELPHALAN`・`TALAZOPARIB`・`VORELOXIN`・`OLAPARIB` 18/18、例外は `NIRAPARIB` 16/17・`TOPOTECAN` 17/18；再現出力: `results/sensitivity_primary_secondary_overlap.csv`）。したがって PRISM Secondary は**独立細胞株での再現検証ではなく、同一細胞株での用量反応確認（intra-line dose-response confirmation）**として解釈します。
- **検証区分（名目 `sec_validated` vs 多重検定補正 `sec_fdr_validated`；BH-FDR は Welch 検定由来）**:
  - `NIRAPARIB`: Ewing Sec `n = 5`, `IC50 = 0.47 µM`, `Welch p = 6.65e-4, BH-FDR = 0.026, MWU p = 1.83e-4`（`sec_validated = True`, **`sec_fdr_validated = True`**）, PK `1.45x`（Reachable）＋ Pan-Sarcoma Primary `FDR = 0.045`。
  - `TOPOTECAN`: Ewing Sec `n = 5`, `IC50 = 0.0090 µM`, `Welch p = 0.0017, BH-FDR = 0.047, MWU p = 2.33e-4`（`sec_validated = True`, **`sec_fdr_validated = True`**）, PK `1.09x`（Reachable; 単用量の Primary では汎毒性判定だが 8点用量反応で回復。ChEMBL 自動照合上の FDA 欄は `unchecked`、PMDA は `approved`）。
  - `TALAZOPARIB`: Ewing Primary `FDR = 0.022`, Sec `n = 5`, `IC50 = 0.022 µM`（454.2x 選択性）, `Welch p = 0.0090, BH-FDR = 0.123, MWU p = 5.47e-4`（`sec_validated = True`［名目基準通過］, **`sec_fdr_validated = False`**）, PK `0.51x`（Borderline; `t1/2 ~90 h`）。対照的に `OLAPARIB` は **Pan-Sarcoma Secondary（`n = 18`）で `>10 µM` Inactive**、**Ewing Secondary（`n = 5`）でも `IC50 = 1.91 µM`（`Welch p = 0.0297, BH-FDR = 0.231, MWU p = 0.0111`; `sec_validated = True`, `sec_fdr_validated = False`）**と `TALAZOPARIB` より約 87 倍弱い。
  - `MELPHALAN`: Ewing Primary `FDR = 0.009`, Sec `n = 5`, `IC50 = 0.91 µM`（4.8x）, `Welch p = 0.0129, BH-FDR = 0.146, MWU p = 0.0087`（`sec_validated = True`［名目基準通過］, **`sec_fdr_validated = False`**）, PK `2.53x`（Reachable）, HC3 `Robust (Full-Adj FDR)`。
  - `METHOTREXATE`: Ewing Primary `FDR = 0.005`, Sec `n = 3`, `IC50 = 0.34 µM`, `Welch p = 0.478, BH-FDR = 0.791, MWU p = 0.565`（**`sec_validated = False`, `sec_fdr_validated = False`**）, PK `1.92x`（Reachable）, HC3 `Robust (Full-Adj FDR)`（骨肉腫では標準薬、Ewing では非標準）。

## 3. 証拠強度順の研究仮説（要独立・前臨床検証）

### 仮説1（最有力・方法論的ギャップ含む）：`GPX4*` / セレノシステイン生合成・チオレドキシン・Fe-S クラスター軸
- **既知知見との位置づけ**: 高間葉系腫瘍の `GPX4`/フェロトーシス脆弱性は**既知の生物学的パラダイム**（Viswanathan et al., *Nature* 2017）。本解析の寄与は、最新 DepMap 24Q4 における①**Common Essential 除外ギャップ**の定量化、②**PRISM 24Q2 の直接阻害剤非収載（空白域）**の明示、③**交絡調整および Ewing 除外感度分析**による検証にある。
- **Pan-Sarcoma（`n = 82`）**: `Selenoproteins & Thioredoxin Redox` 経路が筆頭（`MWU FDR = 3.78e-4`, `HC3 p = 1.35e-9`）。標準 CE 除外から漏れる `GPX4*` は肉腫平均 `-1.19` vs 対照 `-0.77`（`diff = -0.423, p = 9.57e-8, HC3 full p = 5.13e-4`）。
- **Ewing 除外感度分析（`n = 56` vs 対照 `898`；再現出力: `results/sensitivity_gpx4_ewing_excluded.csv`）**: 効果量は縮小するが主要遺伝子で交絡補正後も有意性が残存（ただし `GLRX3` は Ewing 寄与が大。下表の BH-FDR は対象 **10 遺伝子パネル内**の補正値であり、ゲノムワイド FDR ではない）:

| 遺伝子 | Ewing除外 diff [95% CI] | Welch p | パネルFDR (Welch) | HC3 技術補正p | HC3 全補正β | HC3 全補正p | パネルFDR (HC3) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GPX4*` | `-0.246` `[-0.365, -0.127]` | `1.09e-4` | `1.56e-4` | `7.57e-6` | `-0.200` | `4.99e-3` | `0.010` |
| `PSTK` | `-0.267` `[-0.355, -0.178]` | `9.57e-8` | `9.57e-7` | `1.28e-9` | `-0.204` | `1.25e-4` | `3.13e-4` |
| `FXN` | `-0.274` `[-0.368, -0.180]` | `2.36e-7` | `1.18e-6` | `1.33e-8` | `-0.218` | `3.98e-5` | `1.82e-4` |
| `SEPSECS` | `-0.259` `[-0.383, -0.135]` | `9.64e-5` | `1.56e-4` | `3.08e-5` | `-0.195` | `0.012` | `0.021` |
| `TXNRD1` | `-0.252` `[-0.361, -0.144]` | `1.75e-5` | `4.38e-5` | `8.33e-6` | `-0.141` | `0.022` | `0.031` |
| `ZEB2` | `-0.216` `[-0.311, -0.122]` | `2.48e-5` | `4.96e-5` | `5.81e-6` | `-0.189` | `3.34e-5` | `1.82e-4` |
| `GLRX3` | `-0.107` `[-0.165, -0.049]` | `4.52e-4` | `5.64e-4` | `2.40e-4` | `-0.056` | `0.092` | `0.115` |

- **サブタイプ異質性**: `GPX4*` Chronos 平均は Ewing `-1.57`、UPS `-1.32`、滑膜 `-1.04`、骨肉腫 `-1.03`、脂肪肉腫 `-0.96` に対し、**RMS は `-0.80`（対照 `-0.77`）と差が小さい**ため、「全肉腫一律」ではなく「複数肉腫サブタイプにまたがる依存性」と解釈する。
- **PRISM 24Q2 の空白域・PK 制約**: 直接 GPX4 阻害ツール（`RSL3`, `ML210`, `ML162`, `FIN56`）は PRISM 24Q2 非収載のためウェット検証が必須。代替反応した脂溶性スタチンは通常用量の `PPB > 99%` / nM 遊離濃度が大きな障壁となる。

### 仮説2：Ewing 肉腫に対する `TRIFLURIDINE`（ロンサーフ／tipiracil 配合前提）
- **位置づけ**: **Primary で強いシグナルを得て、同一株の用量反応で低 IC50 の補助的支持を得た候補（独立株再現・Secondary 検証基準は未達）**。
- **定量値**: Primary `n = 12, diff = -1.377, FDR = 1.63e-4`, HC3 full `p = 2.39e-7`（`Robust Full-Adj FDR`）。Secondary `n = 5`（Primary と 5/5 重複）, `IC50 = 0.205 µM`（対照 `0.451 µM`, 2.2x 選択性, `R² = 0.58`）, `AUC diff = -0.091, Welch p = 0.0213, BH-FDR = 0.188, MWU p = 0.0316`（**`sec_validated = False`, `sec_fdr_validated = False`**）。
- **PK 注意**: 臨床遊離 `Cmax/IC50 <= 1.57x` は `PPB > 96%` に基づく**上限推定（Upper Bound）**であり有効濃度到達を保証しない（かつ単剤不可・tipiracil 配合 Lonsurf 必須）。標的 `TYMS` の増殖スコア含有による軽微な過剰補正可能性にも留意。
- **`SLFN11` 相関の交絡（重要修正；再現出力: `results/sensitivity_slfn11_stratified.csv`）**: 肉腫全体（`n = 25`）では `ρ = -0.678, p = 1.98e-4`（ドシエ図表示）を示すが、層別化すると **Ewing のみ（`n = 11`）で `ρ = -0.109, p = 0.750`**、**非 Ewing（`n = 14`）で `ρ = -0.240, p = 0.409`**、**サブタイプ調整 HC3 OLS `p = 0.597`** となり、**Ewing サブタイプによる交絡の可能性が高い**。現時点で `SLFN11` を Ewing 内の予測バイオマーカーとは主張しない（なお `biomarker_expression_drug_correlations.csv` には点眼単剤経路フィルタ等の仕様により非出力）。

### 仮説3：横紋筋肉腫（RMS）における `EMC2` / `MMGT1`（ER 膜複合体）
- **RMS 全体（`n = 12`）の候補**: 両遺伝子とも優先標的かつ HC3 `Robust (Full-Adj FDR)`（`EMC2`: `FDR = 0.023, HC3 p = 3.36e-6`; `MMGT1`: `FDR = 0.030, HC3 p = 1.52e-6`）。
- **融合別層別化（探索的）**: FP-RMS（`n = 7`）と FN-RMS（`n = 5`）で方向性は一致するが、各群内 FDR は未達（`EMC2`: FP `FDR = 0.186` / FN `FDR = 0.558` / 実装分類 `Other`; `MMGT1`: FP `FDR = 0.287` / FN `FDR = 0.592` / 実装分類 `Shared RMS dependency`）。**融合状態を超えた共通性は探索的仮説にとどまる**。

### 仮説4（探索的）：バイオマーカー層別化候補
- `TRILACICLIB`（Phase 2）: `RB1 intact` 群で高感受性（奏効群平均 `-1.13`, 内 FDR `6.71e-4`, 全体 FDR `0.016`, サブタイプ補正 `p = 0.005`; Secondary IC50 未測定のためウェット測定が先決）。
- `VORELOXIN`（Phase 3）: `SLFN11 ρ = -0.69`（内 FDR `0.039`, 全体 FDR `0.230`, サブタイプ補正 `p = 0.466`）, `IC50 = 0.53 µM`, `PK = 0.95x`（Borderline; 増殖・サブタイプ交絡に留意）。

## 4. 独立外部検証（Phase 3A: CTRP v2 & GDSC1/GDSC2）

- **厳密な PRISM 独立性定義**: 患者重複除去**前**の PRISM 測定済み `ModelID`（`n = 919`）に加え、同一 `PatientID` を共有する生物学的兄弟株（`n = 1,015`；`RH-41`↔`Rh4`、`SJRH-30`↔`RH-30`、`MC-IXC`↔`SK-N-MC`）もすべて重複側に分類し、独立群への混入を防止（再現出力: `results/external_cell_line_overlap.csv`）。
- **CTRP v2 直接 `GPX4` 阻害剤・フェロトーシス誘導剤**（`results/external_ctrp_gpx4_validation.csv`；`RSL3`, `ML210`, `ML162` は PRISM 24Q2 に非収載のため化合物レベルで独立）:
  - `RSL3`: Pan-Sarcoma `n = 26`, AUC差 `-0.142` `[-0.212, -0.072]`, `Welch p = 2.84e-4`, `パネルFDR = 0.0020`, `HC3全補正 p = 0.0323`。Ewing 除外（`n = 21`）でも `-0.126` `[-0.209, -0.043]`, `Welch p = 0.0047`, `パネルFDR = 0.0190`。同一患者除外の非 PRISM 独立群（`n = 5`）では方向一致 `-0.078` `[-0.352, +0.196]`, `p = 0.475`（少数検出力限界）。
  - `ML210`: Pan `n = 23`, `-0.129`, `Welch p = 0.0014`, `パネルFDR = 0.0027`／Ewing 除外 `n = 19`, `-0.115`, `p = 0.0084`, `FDR = 0.0190`（非 PRISM 独立 `n = 4`, `-0.074`, `p = 0.330`）。
  - `ML162`: Pan `n = 25`, `-0.094`, `Welch p = 7.40e-4`, `パネルFDR = 0.0020`／Ewing 除外 `n = 20`, `-0.078`, `p = 0.0089`, `FDR = 0.0190`（非 PRISM 独立 `n = 4`, `-0.060`, `p = 0.332`）。
  - `ERASTIN`: Pan `n = 25`, `-0.097`, `Welch p = 0.0020`, `パネルFDR = 0.0027`／**非 PRISM 独立群（`n = 5`）でも `-0.103` `[-0.172, -0.034]`, `Welch p = 0.0132`, `パネルFDR = 0.0528`**。
  - `FLUVASTATIN`: Pan 非有意（`-0.033`, `p = 0.145`）、非 PRISM 独立群（`n = 5`）でも再現せず（`+0.068`）。
- **GDSC2 / GDSC1 Ewing 肉腫 厳密非 PRISM 独立株（`n = 14–16`；`results/external_gdsc_drug_validation.csv`）**:
  - **GDSC2 全 5 剤が独立株群で再現**: `TALAZOPARIB`（`n = 16`, AUC差 `-0.365` `[-0.503, -0.228]`, `Welch p = 4.25e-5`, `FDR = 1.21e-4`, `IC50 = 0.26 µM`, `129x` 選択性）、`TOPOTECAN`（`n = 14`, `-0.213`, `p = 4.77e-4`, `IC50 = 0.15 µM`）、`METHOTREXATE`（`n = 14`, `-0.222`, `p = 2.79e-3`, `IC50 = 0.058 µM`）、`NIRAPARIB`（`n = 15`, `-0.134`, `p = 1.21e-4`, `IC50 = 5.28 µM`）、`OLAPARIB`（`n = 16`, `-0.115`, `p = 4.84e-5`, `IC50 = 8.15 µM`）。
  - **GDSC1 でも再現**: `TALAZOPARIB`（`n = 15`, `-0.378`, `p = 8.73e-4`, `0.12 µM`）、`OLAPARIB`（`-0.102`, `p = 1.89e-4`）、`METHOTREXATE`（`-0.091`, `p = 2.29e-3`）。
- **非収載の明記**: `TRIFLURIDINE`・`MELPHALAN`・`VORELOXIN`・`TRILACICLIB` は CTRP v2 / GDSC1 / GDSC2 いずれにも非収載であり、引き続き独立細胞株・ウェット検証が必要。

## 5. 実患者コホート照合（Phase 3B: TCGA-SARC PanCancer Atlas, `n = 251`）

- **対象コホートと非カバー領域**: 成人軟部肉腫 `251` 例（非肉腫 `Desmoid/Aggressive Fibromatosis` 2例除外；`LMS = 99, DDLPS = 58, UPS = 50, MFS = 25, SS = 10, MPNST = 9`；OS イベント `96/251`、PFS `136/251`）。**ユーイング肉腫・横紋筋肉腫・骨肉腫は含まれない**。
- **細胞株整合性（94 遺伝子・厳密組織型一致＋患者重複除去）**: DepMap 細胞株とのサブタイプ中央値発現相関は `LMS ρ = 0.764`（`n = 13`）、`UPS ρ = 0.660`（`n = 7`）、`SS ρ = 0.633`（`n = 6`）、`DDLPS ρ = 0.594`（`n = 4`；WDLPS・詳細不明脂肪肉腫を除外して改善）、`MFS ρ = 0.593`（`n = 2`）、`MPNST ρ = 0.561`（`n = 8`；重複 1 株除去）（すべて `p < 4.1e-9`）。
- **陽性対照生存解析（年齢・性別・サブタイプ調整 Cox PH）**: `proliferation_score` が OS（`HR = 1.44` `[1.12, 1.85]`, `p = 0.0046`）・PFS（`HR = 1.43` `[1.17, 1.76]`, `p = 5.55e-4`, `FDR = 0.0061`）の予後不良因子、免疫系スコア群が OS 予後良好因子（`HR = 0.65–0.68`, `FDR = 0.0019–0.0052`）。
- **サブタイプ発現差と誠実な陰性結果（予後非関連・バルク純度交絡）**:
  - 主要 11 シグネチャすべてでサブタイプ間有意差あり（`KW FDR = 2.07e-12–0.0144`；`selenocysteine_biosynthesis` は SS/MFS/UPS で高く DDLPS/LMS で低い一方、`gpx4_ferroptosis_defense` は MFS/UPS で高く SS で低い）。
  - 一方、バルク腫瘍 RNA-seq において `seleno_core`（OS `adj HR = 1.00`, `p = 0.991`）・`GPX4`（OS `adj HR = 0.86`, `p = 0.229`）・`selenocysteine_biosynthesis`（OS `adj HR = 1.06`, `p = 0.635`）は**独立した予後因子ではなかった**。
  - `gpx4_ferroptosis_defense`・`GPX4` はサブタイプ調整後も免疫/マクロファージ浸潤と正相関（`β = 0.34–0.41`）、`mesenchymal_emt` は間質/CAF と強相関（`β = 0.64`）しており、**バルク組織の腫瘍純度交絡**に留意が必要（腫瘍グレード列は本データセットに未収録のため未調整）。

## 6. 細胞株 QC 所見と骨肉腫感度分析

- DepMap Public 24Q4 の `Model.csv` で `Osteosarcoma` と分類されている **`ACH-001275`（`OSA 1777`, `CVCL_ZV94`）** に、滑膜肉腫特有の **`SS18--SSX2`**（`FFPM = 8.7436`）が検出され、CRISPR 依存性でも滑膜肉腫型（`SS18 = -0.290` vs 他 OS 中央値 `+0.212`、`BRD9 = -0.670` vs `+0.135`、`SMARCA4 = -0.691` vs `-0.006`）を示し、Cellosaurus の `SYO-1` コンタミ報告と一致。
- **`ACH-001275` 除外骨肉腫感度分析（`n = 17 → 16`；再現出力: `results/sensitivity_osteosarcoma_qc_excluded.csv`）**: 除外により滑膜肉腫様の下振れ（`SS18`: `+0.137 → +0.164`, `BRD9`: `+0.121 → +0.170`, `SMARCA4`: `-0.047 → -0.007`）が解消される一方、骨肉腫の `PSTK`（`-0.802, Welch p = 3.15e-4, パネルFDR = 9.46e-4`）・`FXN`（`-1.033, Welch p = 1.67e-4, パネルFDR = 7.53e-4`）依存性は頑健に維持された（`GPX4*` は平均 `-1.028` 不変, `Welch p = 0.047 → 0.061, パネルFDR = 0.092`；BH-FDR は対象 9 遺伝子パネル内）。

## 7. 主な限界・今後の課題・再現方法

- **主な限界**: 対照群は非肉腫固形がん細胞株（**正常臓器毒性は未評価**）。肝 CYP 代謝プロドラッグ（イホスファミド等）の偽陰性。免疫・腫瘍微小環境・併用療法は対象外。臨床 PK 評価はピーク遊離 `Cmax` ベース。CTRP v2 の厳密非 PRISM 独立群（`n = 4–5`）は検出力が限定的であり、PRISM/CTRP/GDSC のいずれにも非収載の `TRIFLURIDINE` 等はウェット検証が必須。TCGA-SARC は成人軟部肉腫のみのバルク RNA-seq（小児・AYA 肉腫非対象、腫瘍純度交絡あり）。一部薬剤で ChEMBL 自動照合上の FDA 欄が `unchecked` のため、臨床研究計画時は最新の FDA/PMDA 添付文書で最終確認が必要。
- **再現コマンド**: `uv sync && uv run sarcoma-pipeline --config config.yaml`（個別実行例: `--steps sensitivity report`、`--steps external_val report`、`--steps patient_cohort report`。詳細は `README.md` を参照；`KEGG DRUG API` 機能は学術・非商用限定のため既定で無効）。
