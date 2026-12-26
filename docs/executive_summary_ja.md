# 肉腫（Sarcoma）4リポジトリ統合創薬研究ポートフォリオ — エグゼクティブサマリー

> **位置づけ・免責（Research Use Only）**: 本資料は公開の 2D がん細胞株データ・患者トランスクリプトーム・正常組織参照データ・文献 PK パラメータに基づく**研究用仮説生成**の統合解析結果です。医療助言・診療推奨ではなく、臨床効果や正常臓器安全性を証明するものではありません。すべての出力は診断・治療・投与設計・承認申請に使用できません。

---

## 1. ポートフォリオ構成と品質保証（全 4 リポジトリ・自動テスト計 220 件）

| リポジトリ | 主な役割・対象データ | 主な成果物 | 自動テスト | ライセンス |
| :--- | :--- | :--- | :---: | :---: |
| **`sarcoma_drug_discovery`** | DepMap 24Q4・PRISM 24Q2/19Q4・CTRP v2・GDSC1/2・TCGA-SARC・TARGET-OS・GTEx v10・HPA・公開 scRNA-seq（`GSE131309` / `GSE152048`）の統合探索パイプライン | 標的・薬剤候補、Phase 3A/3B、Tracks A/C、Pillar 1 正常臓器安全評価、`scrna_dissection` | **140** passed (既存 seaborn 警告 20 件のみ) | MIT |
| **`sarcoma_rna_classifier`** | 290 遺伝子パネル・サンプル内独立正規化（`zscore` / `rank`）による肉腫 RNA サブタイプ分類 & OOD 検出（TCGA-SARC + TARGET-OS 学習 → DepMap / GEO ゼロショット検証） | 内部 CV、DepMap ドメインシフト、NCBI GEO 4 コホート独立患者検証 | **17** passed (**0** warnings) | MIT |
| **`sarcoma_qsp_simulator`** | 臨床 PK/PD 腫瘍増殖（Simeoni 4 コンパートメント ODE）・参照併用モデル（Pillar 2）および 5 状態フェロトーシス ODE（Pillar 3）・第 II 相設計参照グリッド | 10 剤 PTA、Bliss/Loewe 参照併用、5 分割 OOF 較正、`η` 感度スイープ、Simon 2-stage | **28** tests collected | MIT |
| **`cancer_screen_qc`** (`v0.1.0`) | 汎がん細胞株・薬剤スクリーンの自動 QC 監査 CLI（系統×融合、クロスデータセット重複/ドリフト、用量反応曲線、独立性監査） | `qc_summary.json`、コミュニティ共有ドラフト 2 本（**手動レビュー前提**） | **35** passed (**0** warnings) | MIT |

- 公開状況: `sarcoma_drug_discovery`（公開済み: `https://github.com/rizumita/sarcoma_drug_discovery`）、`cancer_screen_qc`（`v0.1.0` リリース準備完了・公開操作は手動実施予定）。すべての解析 JSON は厳格 RFC 8259 準拠で入力ファイルの SHA-256 来歴を記録し、CSV は `inf` ゼロ、個人情報（PII）ゼロです。

---

## 2. 主要な生物学的発見・既存薬リポジショニング仮説

### 2.1 `GPX4*` / セレノシステイン生合成・Fe-S 軸（方法論的ギャップ＋CTRP v2＋正常臓器リスク）
- **既知知見との位置づけ**: 間葉系腫瘍における `GPX4`/フェロトーシス脆弱性は既知概念（Viswanathan et al., *Nature* 2017）。本解析の寄与は、①DepMap 24Q4 の **Common Essential (CE) 除外ギャップ定量化**、②**PRISM 24Q2 における直接 `GPX4` 阻害剤非収載**の明示、③**CTRP v2 による独立化合物検証と交絡・Ewing 除外感度分析**、④**GTEx v10 / HPA 正常臓器リスクの定量対比**にあります。
- **Pan-Sarcoma（`n = 82` vs 非肉腫固形がん `n = 898`）**: `Selenoproteins & Thioredoxin Redox` が最上位経路（`MWU FDR = 3.78e-4`, `HC3 p = 1.35e-9`）。CE 除外から漏れる `GPX4*` は肉腫平均 `-1.19` vs 対照 `-0.77`（`diff = -0.423, p = 9.57e-8, HC3 full p = 5.13e-4`）。ただし **RMS は `-0.80`（対照 `-0.77`）と差が小さく**、全肉腫一律ではなく複数サブタイプ（Ewing `-1.57`, UPS `-1.32`, SS `-1.04`, OS `-1.03`, LPS `-0.96`）にまたがる依存性です。
- **Ewing 除外感度分析（`n = 56`、10 遺伝子パネル内 BH-FDR）**: `GPX4*`（`-0.246, Welch p = 1.09e-4, HC3 p = 0.005`）、`PSTK`（`-0.267, p = 9.57e-8, HC3 p = 1.25e-4`）、`FXN`（`-0.274, p = 2.36e-7, HC3 p = 3.98e-5`）、`SEPSECS`（`-0.259, p = 9.64e-5, HC3 p = 0.012`）、`TXNRD1`（`-0.252, p = 1.75e-5, HC3 p = 0.022`）、`ZEB2`（`-0.216, p = 2.48e-5, HC3 p = 3.34e-5`）で交絡補正後も有意性が維持（`GLRX3` は `HC3 p = 0.092`）。
- **CTRP v2 検証（直接 `GPX4` 阻害剤・PRISM 非収載）**: `RSL3`（Pan `n = 26, AUC差 = -0.142 [-0.212, -0.072], p = 2.84e-4, パネルFDR = 0.002, HC3 p = 0.032`；Ewing 除外 `n = 21: -0.126, p = 0.005, FDR = 0.019`）、`ML210`（Pan `n = 23: -0.129, FDR = 0.003`）、`ML162`（Pan `n = 25: -0.094, FDR = 0.002`）、`ERASTIN`（Pan `n = 25: -0.097, FDR = 0.003`；厳密非 PRISM 独立 `n = 5` でも `-0.103, p = 0.013, FDR = 0.053`）。一方 `RSL3`/`ML210`/`ML162` の非 PRISM 独立群は `n = 4–5` と検出力が限られます（`FLUVASTATIN` は再現せず）。
- **正常臓器リスクの重大差（Pillar 1: GTEx v10 + HPA）**: **`GPX4`** は `High_Vital_Organ_Risk`（最大 **`317.31 TPM`** `Nerve_Tibial`、中央値 `229.08 TPM`、肝細胞 `177.28` / 膵島 `171.97 TPM`、HPA IHC `Medium`/`Enhanced`）。対照的に上流セレノシステイン合成系 **`PSTK`**（最大 **`4.78 TPM`** `Brain_Spinal_cord_cervical_c-1`、HPA IHC `Medium`/`Approved`）および **`SEPSECS`**（最大 **`13.09 TPM`** `Liver`、肝細胞 `16.12 TPM`、IHC `missing`/`unmeasured`）は **`Moderate_Caution`**（ただし未測定 IHC は安全を意味しない）。なお `FXN` は低バルク RNA（最大 `3.07 TPM`）でも両アレル欠損で Friedreich 失調症（心筋症・神経変性）を起こすため、低 RNA＝安全とはみなしません。

### 2.2 Ewing 肉腫の陽性対照・独立検証（GDSC2）と `TRIFLURIDINE` 交絡
- **既知ドライバー再現**: `FLI1`（Ewing **3 位 / 16,393**, `mean_diff = -0.958, FDR = 7.12e-5`）、`PAX3`/`FOXO1`（FP-RMS 選択的）。
- **PRISM Secondary（同一株重複 `100%` の確認）**: Ewing 測定株は全対象薬で Primary と 100% 重複（独立検証ではない）。`NIRAPARIB`（`IC50 = 0.47 µM, BH-FDR = 0.026`）と `TOPOTECAN`（`0.0090 µM, BH-FDR = 0.047`）が `sec_fdr_validated = True`、`TALAZOPARIB`（`0.022 µM, 454.2x, BH-FDR = 0.123`）と `MELPHALAN`（`0.91 µM, BH-FDR = 0.146`）が名目検証のみ、`METHOTREXATE` は未達。`OLAPARIB` は Pan-Sarcoma Secondary で `>10 µM` Inactive。
- **GDSC2 厳密非 PRISM 独立株検証（`n = 14–16`、同一患者兄弟株も除外）**: Ewing 肉腫で全 5 剤が再現 — **`TALAZOPARIB`**（`n = 16, -0.365, p = 4.25e-5, FDR = 1.21e-4, IC50 = 0.26 µM`）、**`TOPOTECAN`**（`n = 14, -0.213, p = 4.77e-4, FDR = 5.97e-4, 0.15 µM`）、**`METHOTREXATE`**（`n = 14, -0.222, p = 0.003, FDR = 0.003, 0.06 µM`）、**`NIRAPARIB`**（`n = 15, -0.134, p = 1.21e-4, FDR = 2.01e-4, 5.28 µM`）、**`OLAPARIB`**（`n = 16, -0.115, p = 4.84e-5, FDR = 1.21e-4, 8.15 µM`）。
- **`TRIFLURIDINE`（Lonsurf／tipiracil 配合必須）**: Primary `n = 12, diff = -1.377, FDR = 1.63e-4, HC3 p = 2.39e-7`、Secondary `n = 5`（5/5 重複）`IC50 = 0.205 µM`（`2.2x`, `Welch p = 0.021, BH-FDR = 0.188`、検証基準未達）。肉腫全体の `SLFN11` 相関（`n = 25, ρ = -0.678, p = 1.98e-4`）は **Ewing 層別化で消失**（Ewing `n = 11: ρ = -0.109, p = 0.750`; 非 Ewing `n = 14: ρ = -0.240, p = 0.409`; サブタイプ調整 `p = 0.597`）しており**交絡の可能性が高い**。CTRP/GDSC いずれにも非収載のため独立検証が未完。QSP の FDA §12.3 反復投与蓄積（`Cmax 2.000×`, `AUC0-12 3.003×`）下でも、非結合率 `fu` 不確実性に強く依存します（第 5 節）。

### 2.3 RMS・実患者コホート（TCGA-SARC / TARGET-OS）・合成致死（Track A）
- **RMS `EMC2`/`MMGT1`**: 全体 `n = 12` で有意（`EMC2`: `FDR = 0.023, HC3 p = 3.36e-6`; `MMGT1`: `FDR = 0.030, HC3 p = 1.52e-6`）。FP-RMS（`n = 7`）/ FN-RMS（`n = 5`）層別化は方向一致だが群内 FDR 未達（探索的仮説）。
- **TCGA-SARC（Phase 3B、成人軟部肉腫 `n = 251`、Ewing/RMS/OS 非収録）**: 11 シグネチャすべてサブタイプ差あり（`KW FDR = 2.07e-12–0.014`）。`proliferation_score` が予後不良因子（PFS `adj HR = 1.43, FDR = 0.006`）だが、`seleno_core`（OS `HR = 1.00, p = 0.991`）・`GPX4`（`HR = 0.86, p = 0.229`）は**独立予後因子ではない**。バルク RNA で `GPX4` がマクロファージ浸潤と正相関（`β = 0.41`）、`mesenchymal_emt` が間質/CAF と強相関（`β = 0.64`）しており純度交絡に注意。
- **TARGET-OS（Track C、小児/AYA 骨肉腫 `n = 88`、年齢中央値 `14.48 歳`, `<18 歳 68/87`）**: cBioPortal 上で生存者（`0:LIVING` `57` 例）の追跡時間が完全欠落（`n_censored = 0`）のため **OS 生存モデルを意図的に抑制**。DepMap 骨肉腫（`ACH-001275` 除外 `n = 23`）との 94 遺伝子中央値相関は `ρ = 0.7028`（`p = 2.90e-15`）。
- **合成致死・耐性（Track A）**: 陽性対照 4/4 未調整方向一致（`RB1_loss→CDK4 p = 1.40e-7`、`adj p = 0.018`）、`MDM2_amp`/`CDK4_amp` は共増幅重複（Jaccard `0.4286`）。耐性発現マーカー（`TRIFLURIDINE–ZEB1 ρ = 0.79`、`TALAZOPARIB/TOPOTECAN–SLFN11 ρ = -0.76/-0.75`）はサブタイプ調整後最小 `FDR = 0.0569`。

---

## 3. 正常臓器安全性・ADC/CAR-T 一次スクリーニングと単一細胞（scRNA-seq）分離解析

### 3.1 Pillar 1: GTEx v10 + HPA 厳格表面プロテオーム
- **母数・除外基準**: GTEx v10（`57,853` 遺伝子 × `68` 組織/細胞種）、HPA 厳格表面プロテオーム **`6,647` 遺伝子**（`validated_plasma_membrane = 1,957`、`predicted_membrane_only = 4,690`；HPA **`Uncertain` 局在 `293` 遺伝子は厳格除外**）。臨床陽性対照リカバリ **`20/23`（`87.0%`）**（未収載: `B4GALNT1, FAP, GPC2`）。
- **一次計算スクリーニング結果**（報告候補 `256` 件、患者測定 `161` 件；全候補 `extracellular_access_verified = False` のため臨床適格ではない）:
  - **`adc_primary_screen_pass = 20`**（うち患者未測定 `3` 件、IHC 未測定 `11` 件。腫瘍内在候補例: `CD70`, `OPN3`, `FAS`, `NECTIN3`, `PIGW`, `SLC38A6`）
  - **`cart_primary_screen_pass = 1`**（**`ADAM12`**：TCGA `ρ_CAF = 0.66` の `caf_stroma_enriched`）
  - **`cart_tumor_intrinsic_screen_pass = 0`**
- **非正規/細胞内蛋白の厳格除外**: **`CEP55`・`SOX11`**（HPA `Uncertain`）、`RAPSN`・`HMMR`・**`PRAME`** は `noncanonical_or_intracellular`（`adc/cart_primary_screen_pass = False`）に分類。ただし **`PRAME`** は細胞外エピトープ報告（**PubMed 29029482**）およびペプチド-HLA 標的化に関する文献注記を保持。

### 3.2 新規: 公開 scRNA-seq による悪性細胞 vs TME 分離 & TME 除去ドメインシフト
- **厳格な統計設計**: 細胞単位の疑似反復を排除し、**`patient × cell_type` raw count 合算擬似バルク（`log2(CP10K+1)`、`n_cells >= 5`）＋患者対応 Wilcoxon 検定（コホート内 BH-FDR）**で評価。
  - `GSE131309_SS_SmartSeq2`（`author_annotated`, `CD45_FACS_sorted`）: `6,951` 細胞、`10` 患者（`12` 検体を患者統合）、`40` 群
  - `GSE131309_SS_10x`（`author_annotated`, `unsorted`）: `9,174` 細胞、`3` 患者、`12` 群
  - `GSE152048_OS_10x`（**`marker_inferred`**・探索的参考値, `unsorted`）: `31,467` QC 通過細胞、`4` 患者、`20` 群
- **標的由来結論**:
  - **`GPX4` = `shared_malignant_and_tme`**（3 コホート一貫）: 悪性細胞固有でもマクロファージ単独でもなく双方で高発現（SS2 Mal `1.28` vs Mac `1.25`, `n = 9`, `p = 0.820`, `FDR = 0.908`；SS 10x `2.59` vs `2.79`, `n = 3`；OS 10x `marker_inferred` `2.61` vs `2.99`, `n = 4`）。バルク TCGA 相関を一部説明しつつ、悪性細胞内 `GPX4` の保持も確認。
  - **`ADAM12` = 3 コホートすべてで CAF 優位**: SS2 CAF `0.84` vs Mal `0.58`（`n = 3`, `p = 0.25`）vs Mac `0.03`（`FDR = 0.0156`）；SS 10x CAF `0.60` vs Mal `0.09`；OS 10x CAF `0.54` vs Mal `0.43` — Pillar 1 の `caf_stroma_enriched` / `cart_tumor_intrinsic_screen_pass = False` を単一細胞解像度で直交支持。
  - **その他主要標的**: **`PRAME`** が滑膜肉腫で最も明確な悪性細胞特異的発現（SS2 Mal `1.58` vs Mac `0.15`, `FDR = 0.0246`）。`CD248`/`CSPG4`/`MCAM`/`GPC3`/`FAP` は CAF/血管内皮優位、`CD276` は悪性細胞＋TME に広範発現。
- **TME 除去ドメインシフト試験**（TCGA-SARC + TARGET-OS `n = 339` 学習・**scRNA 学習露出ゼロ**）:
  - Smart-seq2 原発患者（`n = 9`, `290` 遺伝子, `CD45_FACS_sorted`, 平均 TME `36.5%`）: `p_SS` **`0.020 → 0.518`**（`Δ = +0.498, p = 0.00391`, 予測 SS `0/9 → 6/9`）、DepMap SS 重心コサイン距離 **`0.516 → 0.374`**（`Δ = -0.142, p = 0.00391`, **9/9 例接近**）。
  - 10x unsorted（`n = 3`, `190` 遺伝子, 平均 TME `9.0%`）: `p_SS` **`0.518 → 0.693`**（`Δ = +0.176, p = 0.25`, 予測 SS `2/3 → 3/3`）、DepMap SS 距離 **`0.420 → 0.410`**（`Δ = -0.009, p = 0.25`, 3/3 例同方向）。Smart-seq2 の大きなシフト幅には `CD45` ソーティングによる高い TME 比率が影響。

---

## 4. RNA サブタイプ分類器（`sarcoma_rna_classifier`）と新規 GEO ゼロショット外部検証

- **内部ベンチマーク（290 遺伝子・サンプル内正規化・L2 ロジスティック回帰 `C = 0.1`）**:
  - **純 TCGA-SARC 6 サブタイプ CV**（`n = 251`, プラットフォーム交絡なし）: `acc = 0.725`, `bal_acc = 0.698`, `macro_f1 = 0.701`（`SS F1 = 0.947`, `LMS 0.860`, `DDLPS 0.825`, `MPNST 0.667`, `UPS 0.545`, `MFS 0.364`）。
  - **結合 7 サブタイプ CV**（`n = 339`, 全 OS が TARGET-OS 由来で**交絡あり**）: `acc = 0.799`, `bal_acc = 0.742`, `macro_f1 = 0.745`。
  - **DepMap 転移（`n = 63` QC 除外）**: `acc = 0.524`, `bal_acc = 0.486`。`ACH-001275`（DepMap 登録 OS）は全パネル **`SS` 予測 `p = 0.960`**（`SS18/SSX1/SSX2` 除外 287 遺伝子でも `0.961`）；ただし患者校正 95% 閾値（`0.188/0.191`）では OOD 棄却（ドメインシフト）、DepMap 再校正（`0.361/0.362`）では受容。
- **新規: 独立 NCBI GEO 患者コホート ゼロショット外部検証**（**学習・標準化・プローブ集約に GEO 露出ゼロ**）:

| 課題 / コホート | プラットフォーム / 規模 | `zscore` 成績 | `rank` 成績 | 主な解釈 |
| :--- | :--- | :--- | :--- | :--- |
| **`GSE21122`** (MSKCC STS) | GPL96 `log2` RMA (`n = 106`, `273/290` 遺伝子) | `tcga6` **`acc = 0.868, bal = 0.681, F1 = 0.664`** (漏出 0) | `tcga6` `acc = 0.651, bal = 0.490, F1 = 0.443` (`comb7 0.698`) | 対数尺度一致時は `zscore` が明確に優勢 |
| **`GSE21050`** (FSG STS) | GPL570 **`linear`→`log2p1`** (`n = 283`, `290/290`) | `tcga6` **`acc = 0.283, bal = 0.376, F1 = 0.457`** (漏出 193) | `tcga6` **`acc = 0.537, bal = 0.611, F1 = 0.608`** (漏出 57) | 線形→対数シフトに対し `rank` がより頑健 |
| **OOD: `GSE21050` vs `GSE17674`** (Ewing/ESFT) | 同一 GPL570 (`n = 283` vs `44`) | AUROC **`0.925`** (再校正 ID `94.7%` / OOD 棄却 `68.6%`) | AUROC **`0.971`** (再校正 ID `93.6%` / OOD 棄却 **`84.5%`**) | 未学習 Ewing 患者を高精度分離（厳密 Ewing `n = 32` でも `0.971`） |
| **OOD: `GSE21050` vs `GSE108022`** (RMS) | GPL570 vs RNA-seq (**交絡あり**, `n = 283` vs `96`) | AUROC `0.803` (再校正棄却 `35.0%`) | AUROC **`0.888`** (再校正棄却 `60.0%`) | プラットフォーム差の影響が残存 |
| **OOD: RNA-seq OOF vs `GSE108022`** (RMS) | 同一 RNA-seq (`n = 339` vs `96`, 生閾値) | AUROC **`0.997`** (ID `95.3%` / 棄却 **`100.0%`**) | AUROC **`0.997`** (ID `95.0%` / 棄却 **`100.0%`**) | 同一モダリティでは無調整閾値で完全分離 |

- **閾値シフトの誠実な報告**: マイクロアレイ患者コホートに TCGA RNA-seq の**生** 95% 閾値（`zscore 0.188`, `rank 0.046`）をそのまま当てると、`GSE21050` の ID 受容率は **`0.0%`**（全例棄却）となります。プラットフォーム内 5 分割再校正（`zscore 0.394`, `rank 0.084`）により実用的な ID 受容と OOD 棄却が両立しました。

---

## 5. 臨床 PK/PD & フェロトーシス QSP シミュレータ（`sarcoma_qsp_simulator`）

- **Pillar 2（56 日間・1,000 回 MC PTA）**:
  - **`DOXORUBICIN`（2 コンパートメント IV）**: FDA ラベル CL 整合の単回総 **`AUC = 3.35 µM·h`**（ラベル範囲 `2.27–5.68`）に較正した結果、**血漿遊離濃度のみに基づく Hill モデルでは Pan-Sarcoma 静止 PTA = `0.0%`**（細胞内取り込み・核 DNA インターカレーション残留が表現できない重要限界）。
  - **`TRIFLURIDINE`（FDA §12.3 反復投与蓄積 + 二重 `fu`）**: `cmax_accum_ratio = 2.000`, `auc0_12_accum_ratio = 3.003`。Pan-Sarcoma 静止 PTA は **`fu = 0.04`（上限）で `80.1%`**（Ewing `98.4%`）vs **`fu = 0.01`（保守的）で `21.2%`**（Ewing `42.9%`）。
  - **PARP 阻害薬等**: `OLAPARIB` Pan `38.9%`（Ewing `76.0%`；外挿 `34` 例除外感度では `96.5%` へ上振れする選択バイアスに注意）、`NIRAPARIB` `29.2%`（Ewing `57.9%`）、`TALAZOPARIB` `21.8%`（Ewing `38.9%`）。併用表は実測相乗性データを含まないため Bliss/Loewe 参照モデル予測（未検証）として区分。
- **Pillar 3（5 状態フェロトーシス ODE：OOF 予測性能は未確立）**:
  - 患者 `339` 例（TCGA-SARC `251` RSEM + TARGET-OS `88` TPM；コア 12 遺伝子中 9 測定、`TFRC`/`FTH1`/`ACSL4` 欠損は中立値）。
  - 厳格 5 分割 OOF CV: `GPX4_Chronos`（`n = 72`, 収束 `2/5`）生 ODE `ρ = +0.106` vs 単一遺伝子 `FTH1` `+0.203`・Ridge `+0.197`；`CTRPv2_RSL3_AUC`（`n = 25`, 収束 `2/5`）`+0.383` vs Ridge `+0.229`・単一 `+0.021`；`ML162` `+0.243`（Ridge `+0.217`）；`ML210` `+0.011`（Ridge `+0.251`）；`ERASTIN` `-0.063`（Ridge `+0.371`）。ベースラインに対する明確な優位性は未確立。
  - **`η_fsp1` 阻害効率感度スイープ（`High_AIFM2_Q4`, `n = 85`, `eta_gpx4 = 0.88`, 主重み `converged_folds_mean [1,4]`）**: `GPX4i` 耐性救済率は `0.0%`（`η_fsp1 = 0.00`）→ `33.3%`（`0.40`）→ `59.3%`（`0.60`）→ `88.9%`（`0.75`）→ **`98.8%`**（`0.88`, `V_0` 正規化 Bliss excess `0.559`）。併用は `GPX4`（`High_Vital_Organ_Risk`）と `AIFM2`（`Moderate_Caution`, IHC 未測定）の双方リスクを伴う。
- **独立 第 II 相試験設計 参照グリッド（ODE 予測から完全分離・片側 `α = 0.05` 2 群 & 完全網羅 Simon 2-stage Optimal `α = 0.10, power = 0.80` vs SOC `p0 = 0.15`）**: `p1 = 0.30`（`19/3, 39/8`, `EN = 25.32`）、`0.35`（`9/1, 23/5`, `14.61`）、`0.40`（`7/1, 18/4`, `10.12`）、`0.50`（`4/0, 8/2`, `5.91`）、`0.55`（`3/0, 7/2`, `4.54`）。

---

## 6. `cancer_screen_qc` `v0.1.0` コミュニティ QC 監査とレビュー待ちドラフト

公開 4 データセット計 **`1,671,464` 曲線**（評価 `1,647,267`、フラグ `885,886` = `53.78%`）および DepMap **`2,105` モデル**（融合レコードあり `1,670`）を監査し、**人間による手動レビュー待ちの投稿ドラフト 2 本**を作成済み（外部投稿・リポジトリ公開は未実施）:

1. **系統×融合コンコーダンス（`depmap_lineage_fusion_report.md`）**:
   - **高重大度 `lineage_mismatch`（2 件）**: **`ACH-001275`**（`OSA 1777`, `OS` 登録で **`SS18::SSX2` `FFPM = 8.7436`**；`PublicComments` に `SYO1` 取り違え注記あり、OS 除外感度分析で `SS18/BRD9/SMARCA4` 歪みを解消しつつ `PSTK`/`FXN` 依存性を維持）、**`ACH-002047`**（`HIRS-BM`, `UCS` 登録で **`PAX3::FOXO1` `FFPM = 0.474`**；異所性分化の可能性も含め非断定的に確認依頼）。
   - **中重大度 `unusual_fusion_context`（3 件）**: `EML4::ALK` in `C10`, `HS-PSS`, `SNU-324`（汚染主張ではなく文脈確認メモ）。`expected_fusion_absent` 1 件（`ACH-001274` / `SW982`）。
2. **用量反応曲線健全性（`prism_dose_response_qc_report.md`）**:
   - **PRISM Secondary 19Q4**（`701,004` 曲線）: `slope < 0` **`192,155`**（うち反転漸近線 `165,195`）、`slope <= 0` かつ有限 `IC50` **`3,049`** → **STR 通過（`passed_str_profiling == True`）`2,993`**（`IC50 > 0`: `2,981`, `== 0`: `12`）、**STR 不合格 `56`**。
   - **CTRP v2**（`395,263` 曲線）: `slope < 0` **`65`**、`slope == 0` **`20,907`**、STR 列なしのため **`not_available = 395,263`**（決して `passed` 扱いしない）。
   - **GDSC1 / GDSC2**: `IC50` 濃度範囲外 **`203,105`**（`60.96%`）/ **`174,545`**（`72.12%`）— 4PL パラメータ/STR 列非収載、不活性ペアの外挿値のため測定範囲打ち切りを推奨。
   - クロスデータセット: 同一患者重複クラスタ `163`（`359` モデル）、注釈ドリフト `25`、未マッピング `47`。Sanger Cell Model Passports ローダーは `v0.2` 予定。

---

## 7. 主な限界・免責・再現コマンド

- **主な限界**: 2D 細胞株は肝代謝プロドラッグ偽陰性・正常臓器毒性未評価。Bulk RNA-seq（TCGA-SARC / TARGET-OS）は腫瘍純度交絡の影響を受け、小児・AYA は骨肉腫のみカバー（Ewing/RMS バルク RNA-seq は cBioPortal 非収載）。TARGET-OS は生存追跡期間欠落により OS 解析を抑制。scRNA-seq `GSE152048` は `marker_inferred` かつ `n = 3–4` 比較は低検出力。QSP の `DOXORUBICIN` は血漿駆動モデルの限界があり、フェロトーシス ODE の OOF 性能は未確立。ADC/CAR-T 候補は全件 `extracellular_access_verified = False`。一部薬剤（例: `TOPOTECAN`）は ChEMBL 自動照合の FDA 欄が `unchecked` のため、最新添付文書での最終確認が必要。
- **再現コマンド（各リポジトリルートで実行）**:
  - `sarcoma_drug_discovery`: `uv sync && uv run sarcoma-pipeline --config config.yaml`（個別: `--steps scrna_dissection report`, `--steps therapeutic_window report`, `--steps external_val report`, `--steps patient_cohort report`, `--steps pediatric_cohort report`, `--steps sl_resistance report`）／テスト: `.venv/bin/pytest -q`
  - `sarcoma_rna_classifier`: `.venv/bin/sarcoma-rna-clf evaluate ...` & `external-geo ...`／テスト: `.venv/bin/pytest -v`
  - `sarcoma_qsp_simulator`: `sarcoma-qsp run-all --discovery-dir <path> --output-dir results`／テスト: `.venv/bin/pytest -v`
  - `cancer_screen_qc`: `uv run cancer-screen-qc audit --depmap-model ... --depmap-fusions ... --prism-secondary ... --gdsc ... --ctrp ... --out results/`／テスト: `.venv/bin/pytest -v`
- **データライセンス**: ソースコードはすべて MIT License。各公開データセット（DepMap, PRISM, CTRP v2/ORCESTRA, GDSC, TCGA-SARC, TARGET-OS, GTEx v10, HPA [CC BY-SA], NCBI GEO `GSE21122`/`GSE21050`/`GSE17674`/`GSE108022`/`GSE131309`/`GSE152048`）は元提供元の利用規約に従います。`KEGG DRUG API`（学術・非商用限定）は既定無効。

*英語版サマリー: [docs/executive_summary_en.md](executive_summary_en.md)*
