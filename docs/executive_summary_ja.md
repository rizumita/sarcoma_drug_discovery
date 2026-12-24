# 肉腫（Sarcoma）公開オミクス統合解析パイプライン — 研究概要（A4 1枚サマリー）

> **位置づけ・免責**: 本資料は公開 2D がん細胞株データセットに基づく**研究用仮説生成**の解析結果です。医療助言・診療推奨ではなく、臨床効果や正常臓器安全性を示すものではありません。治療判断への利用はできません。

## 1. 概要・再現性

| 項目 | 内容 |
| :--- | :--- |
| **データ基盤** | DepMap Public 24Q4（CRISPR / 発現 / 変異・CN / 融合遺伝子）、PRISM Repurposing Public 24Q2（6,533化合物）、PRISM Secondary 19Q4（8点用量反応曲線）、臨床遊離 `Cmax`（Liston & Davis *Clin Cancer Res* 2017 `PMC5511563` + FDA 添付文書）、PMDA/FDA 承認情報 |
| **コホート** | 患者重複除去後 — **CRISPR**: 肉腫 `n = 82` vs 非肉腫固形がん `n = 898` ／ **PRISM**: 肉腫 `n = 51` vs 対照 `n = 713` |
| **統計・交絡管理** | Welch の t 検定 + BH-FDR（補助 MWU）、培養形態（`GrowthPattern`）・発現ベース増殖スコア・年齢層・性別を調整した **HC3 ロバスト OLS**、mRNA 発現検証、遺伝子/発現バイオマーカー層別化 |
| **ソフトウェア品質** | Python 完全再現可能パイプライン（`pytest` 自動テスト **84 件通過**、MIT License） |
| **リポジトリ** | `https://github.com/rizumita/sarcoma_drug_discovery`（公開設定後アクセス可） |

## 2. 妥当性確認（既知の陽性対照の自動再現）

- **既知ドライバー標的**: `FLI1`（Ewing 肉腫 **3位 / 16,393**, `mean_diff = -0.958`, `FDR = 7.12e-5`）、`PAX3` / `FOXO1`（FP-RMS で顕著に高依存: `PAX3 p = 0.004`, `FOXO1 p = 1.24e-4`）。
- **既知の肉腫関連薬（Ewing 肉腫）**:
  - `MELPHALAN`: Primary `FDR = 0.009`, Secondary IC50 `0.91 µM`（4.8x 選択性, 直交検証 `✓`）, 遊離 `Cmax/IC50 = 2.53x`（Reachable）, HC3 `Robust (Full-Adj FDR)`。
  - `TOPOTECAN`: Secondary FDR 有意, IC50 `0.0090 µM`, `Cmax/IC50 = 1.09x`（Reachable; 単用量の Primary では汎毒性判定だが 8点用量反応で回復）。
  - `TALAZOPARIB`: Primary `FDR = 0.022`, Secondary IC50 `0.022 µM`（**454.2x** 選択性, `✓`）, `Cmax/IC50 = 0.51x`（Borderline; `t1/2 ~90 h`）, `SLFN11 ρ = -0.57`。一方、`OLAPARIB` は Secondary `>10 µM`（Inactive）となり、単剤臨床試験の陰性結果と整合。
  - `NIRAPARIB`: Ewing Secondary FDR 有意（IC50 `0.47 µM`, `Cmax/IC50 = 1.45x` Reachable）＋ Pan-Sarcoma Primary `FDR = 0.045`。
  - `METHOTREXATE`: Ewing Primary `FDR = 0.005`, Secondary IC50 `0.34 µM`（`R² = 0.76`）, `Cmax/IC50 = 1.92x`（Reachable）, HC3 `Robust (Full-Adj FDR)`, `SLFN11 ρ = -0.64`（骨肉腫では標準薬、Ewing では非標準）。

## 3. 比較的未開拓な研究仮説（前臨床・ウェット検証候補）

1. **Ewing 肉腫に対する `TRIFLURIDINE`（ロンサーフ配合成分）**
   - Primary `mean_diff = -1.377`, `FDR = 1.63e-4`、Secondary IC50 `0.21 µM`（2.2x 選択性, `R² = 0.58`）、臨床遊離 `Cmax/IC50 <= 1.57x`（**Upper Bound**; 単剤は速やかに分解されるため tipiracil 配合の Lonsurf/TAS-102 が必須）。
   - HC3 全補正 `p = 2.39e-7`（`Robust (Full-Adj FDR)`）、`SLFN11` 発現相関 `ρ = -0.68`（`p = 1.98e-4`, `n = 25`）。標的 `TYMS` が増殖スコア含有遺伝子のための軽微な過剰補正可能性にも留意が必要。
2. **汎肉腫の `GPX4*` / セレノシステイン生合成・チオレドキシン還元・Fe-S クラスター軸**
   - キュレーション経路解析で `Selenoproteins & Thioredoxin Redox`（`MWU FDR = 3.78e-4`, `HC3 p = 1.35e-9`）、`Selenocysteine Biosynthesis & Translation`（`MWU FDR = 0.010`, `HC3 p = 0.005`）、`Iron-Sulfur (Fe-S) Cluster Biogenesis`（`MWU FDR = 0.012`, `HC3 p = 0.030`）が上位に濃縮。
   - **Common Essential 除外ギャップ**: `GPX4*` は標準の CE 除外フィルタで落とされるが、全遺伝子比較では肉腫平均 `-1.19` vs 対照 `-0.77`（`mean_diff = -0.42`, `p = 9.57e-8`, `HC3 p = 5.13e-4`, `Robust (Full-Adj FDR)`）と最大の選択的脆弱性を示す（Ewing `-1.57`, 骨肉腫 `-1.03`, RMS `-0.80`）。
   - **ライブラリの空白域**: 直接 GPX4 阻害ツール化合物（`RSL3`, `ML210`, `ML162`, `FIN56`）は PRISM Repurposing 24Q2 非収載のため、肉腫株パネルでの直接ウェット検証が求められる。
3. **横紋筋肉腫（RMS）における ER 膜複合体 `EMC2` / `MMGT1`**
   - 両遺伝子とも RMS 優先標的かつ HC3 `Robust (Full-Adj FDR)`（`EMC2`: `FDR = 0.023`, `HC3 p = 3.36e-6`; `MMGT1`: `FDR = 0.030`, `HC3 p = 1.52e-6`）を示し、FP-RMS・FN-RMS に共通した脆弱性候補。
4. **バイオマーカー層別化候補（探索的）**
   - `VORELOXIN`（Phase 3）: `SLFN11 ρ = -0.69`（内 FDR `0.039`）、Secondary IC50 `0.53 µM`, `Cmax/IC50 = 0.95x`（Borderline; `TOP2A` 標的のため増殖交絡に注意）。
   - `TRILACICLIB`（Phase 2）: `RB1 intact` 群で高感受性（奏効群平均 `-1.13`, 内 FDR `6.71e-4`, 全体 FDR `0.016`, サブタイプ補正 `p = 0.005`; Secondary IC50 未測定）。

## 4. 副次的なデータ品質（QC）所見

- DepMap Public 24Q4 の `Model.csv` で `Osteosarcoma` と分類されている **`ACH-001275`（`OSA 1777`, `CVCL_ZV94`）** において、`OmicsFusionFiltered.csv` に滑膜肉腫特有の **`SS18--SSX2`**（`FFPM = 8.7436`）が検出され、CRISPR 依存性でも滑膜肉腫に近い挙動（`SS18 = -0.290` vs 他OS中央値 `+0.212`、`BRD9 = -0.670` vs `+0.135`、`SMARCA4 = -0.691` vs `-0.006`）を示した。Cellosaurus 上の `SYO-1` コンタミ報告と一致し、骨肉腫コホート解析での留意点として有用。

## 5. 主な限界と再現方法

- **主な限界**: 対照群は非肉腫固形がん細胞株（**正常臓器毒性は未評価**）。肝 CYP 代謝プロドラッグ（イホスファミド等）の偽陰性。免疫・腫瘍微小環境・併用療法は対象外。臨床 PK 評価はピーク遊離 `Cmax` ベース（`AUC` / `t1/2` / 腫瘍内集積は個別確認が必要）。2D 株データのため、オルガノイド/PDX 等の前臨床検証が必須。
- **再現コマンド**: `uv sync && uv run sarcoma-pipeline --config config.yaml`（詳細は `README.md` を参照；`KEGG DRUG API` 機能は学術・非商用限定のため既定で無効）。
