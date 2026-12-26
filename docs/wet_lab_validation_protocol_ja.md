# 肉腫（Sarcoma）探索研究 — 優先ウェット検証プロトコル（A4 1〜2枚案）

> **Research Use Only（非臨床・研究用）**: 本書は公開オミクスデータ・計算モデル（`sarcoma_drug_discovery` `v0.2.0` 等）から抽出した仮説を実験室で検証するための**初期試験案**です。ヒト臨床での有効性・安全性・投与量を保証するものではなく、治療判断には使用できません。

## 目的

計算解析で絞り込まれた最優先仮説 3 件について、最小限のリソースで **Go / No-Go を明確に判定できる前臨床ウェット実験** を提案します。

---

## 実験 1：独立非 PRISM Ewing 株での `TRIFLURIDINE` 遊離濃度 IC50 ＋ 正常細胞カウンタスクリーン

### 計算上の根拠と未検証点
- PRISM Primary では Ewing 肉腫で強いシグナル（`n=12`, `diff=-1.377`, `FDR=1.63e-4`, HC3 `p=2.39e-7`）を示す一方、PRISM Secondary の Ewing 5 株は **5/5 が Primary と重複**し、Secondary 検証基準は未達（`Welch p=0.0213`, `BH-FDR=0.188`）。
- CTRP v2 / GDSC1 / GDSC2 のいずれにも **非収載** のため、完全独立細胞株での用量反応が未実施。
- 臨床曝露は **tipiracil 配合（ロンサーフ）が前提**。FDA §12.3 の反復投与蓄積（Cmax ~2倍・AUC₀₋₁₂ ~3倍）と蛋白結合率下限（`>96%` → 非結合率 **`fu <= 0.04`** 上限）により、28日静止 PTA は `fu=0.04`（`80.1%`）と `fu=0.01`（`21.2%`）で大きく分岐。
- 肉腫全体の `SLFN11` 相関はサブタイプ交絡の可能性が高い（Ewing 内 `ρ=-0.109, p=0.750`、サブタイプ調整後 `p=0.597`）。

### 推奨デザイン
- **細胞パネル**: PRISM 24Q2 非収載かつ同一患者兄弟株（`RH-41`↔`Rh4` 等）を含まない独立 **Ewing 肉腫 ≥ 6 株**（可能なら `SLFN11` 高/低をバランス配置）＋ 陽性対照として既存 GDSC2 再現薬 **`TALAZOPARIB`** / **`TOPOTECAN`**。
- **正常対照**: ヒト正常線維芽細胞および骨髄系/造血前駆細胞（CD34+ または CFU-GM アッセイ等、用量制限毒性評価）。
- **処置条件**: **血清非結合濃度補正（LC-MS/MS または培地中 `fu` 実測）** を行った 10 点希釈（例: `0.001–10 µM`）、72 時間および 120 時間（代謝拮抗薬の遅発効果評価）、必要に応じて **tipiracil 共存条件** を比較。
- **測定項目**: CellTiter-Glo（ATP）＋ 生細胞イメージング（または Caspase-3/7）による **実測 IC50・Emax・AUC**、および正常細胞との選択性指数 **`SI = IC50_normal / IC50_Ewing`**。

### Go / No-Go 判定基準（例）
- **Go**: 独立 Ewing ≥ 4/6 株で実測遊離 `IC50 <= 0.16 µM`（保守 `fu=0.01` 想定の Day-12 `Cu,max` 水準）かつ **`SI >= 3`**（`TALAZOPARIB` 対照と同等以上の再現性）。
- **No-Go**: 独立株で `IC50 > 0.65 µM`（上限 `fu=0.04` 想定でも未達）または正常造血細胞で `SI < 1.5`。

---

## 実験 2：フェロトーシス治療域（`PSTK`/`SEPSECS` vs `GPX4`）＆ `GPX4i × FSP1i` 6×6 相乗性マトリクス

### 計算上の根拠と未検証点
- 汎肉腫で `GPX4*` 軸が強い依存性を示し（Ewing 除外 `n=56` でも `GPX4` `HC3 p=0.005`, `PSTK` `p=1.25e-4`, `FXN` `p=3.98e-5`）、独立 **CTRP v2** でも `RSL3`/`ML210`/`ML162`/`ERASTIN` が再現。
- 一方 GTEx v10 では **`GPX4` が末梢神経 `Nerve_Tibial` `317.31 TPM`（`High_Vital_Organ_Risk`）** と高発現なのに対し、同じセレノシステイン生合成経路の **`PSTK`（最大 `4.78 TPM`）**・**`SEPSECS`（最大 `13.09 TPM`、IHC 未測定）** は相対的に低発現（`Moderate_Caution`）。
- scRNA-seq（`GSE131309`/`GSE152048`）では `GPX4` は **`shared_malignant_and_tme`**（SS2 がん細胞 `1.28` vs マクロファージ `1.25`, `p=0.820`）であり、腫瘍内免疫細胞への影響も留意が必要。
- **`sarcoma_qsp_simulator` のフェロトーシス 5 状態 ODE は OOF 予測性能未確立**であり、仮説の `GPX4i+FSP1i` 併用効果は `η_fsp1` 値に強く依存（高 `AIFM2` 群で `0.88→98.8%`, `0.40→33.3%`, `0.00→0%`）。**実測併用マトリクスが必須。**

### 推奨デザイン
- **細胞パネル**: `GPX4` 高感受性群（Ewing / UPS 各 ≥ 2 株）vs 低感受性・高 `AIFM2` 群（**RMS** 等 ≥ 2 株）＋ 正常対照（ヒト正常線維芽細胞、**iPS 由来心筋細胞／腎近位尿細管上皮細胞**、可能なら末梢神経細胞）。
- **併用実験**: **`GPX4` 阻害薬（`RSL3` または `ML210`）× `FSP1` 阻害薬（`iFSP1` 等）** の **6×6 チェッカーボード**（＋レスキュー確認として **Ferrostatin-1 / Liproxstatin-1** 添加群を必須配置し、非特異的毒性ではなくフェロトーシス特異的死滅であることを証明）。
- **標的比較**: `GPX4` ノックアウト/阻害 vs **`PSTK`・`SEPSECS` CRISPR KO または siRNA** による正常細胞 vs 肉腫細胞の生存率・脂質過酸化（BODIPY-C11）・GPX4 タンパク質減少量の比較。

### Go / No-Go 判定基準（例）
- **Go**:
  - Ferrostatin-1 で死滅が **>= 80% レスキュー** される。
  - 高 `AIFM2`/RMS 群で **Bliss excess >= 0.20 かつ ZIP/Loewe 相乗性** を確認。
  - `PSTK`/`SEPSECS` 抑制が `GPX4` 直接阻害より **正常細胞に対する `SI` が有意に高い**。
- **No-Go**: 正常腎/神経/心筋細胞での `SI < 2`、または Ferrostatin-1 でレスキューされない非特異的毒性。

---

## 実験 3：生細胞 FACS 表面トポロジー・内在化試験（`PRAME` / `CD276` / `ADAM12`）

### 計算上の根拠と未検証点
- 柱①の計算一次選別では `adc_primary_screen_pass=20`（うち患者未測定 3・IHC 未測定 11）、`cart_primary_screen_pass=1`（**`ADAM12`** のみ）、**`cart_tumor_intrinsic_screen_pass=0`**、**`extracellular_access_verified=0`**。
- scRNA-seq 検証（`GSE131309` 滑膜肉腫 `author_annotated`・`GSE152048` 骨肉腫 `marker_inferred`）で、**`ADAM12` は全 3 コホートで CAF 濃縮**（腫瘍細胞直接標的ではない）、**`PRAME` は最も明確ながん細胞内在発現**（SS2 でがん細胞 `1.58` vs マクロファージ `0.15`, `FDR=0.025`；細胞外エピトープ報告 PubMed `29029482` ありただし通常膜予測陰性）、**`CD276` は広範発現**。

### 推奨デザイン
- **細胞パネル**: 滑膜肉腫株（`PRAME` 高発現）、骨肉腫/UPS 株、および **一次培養ヒト CAF / 正常線維芽細胞**。
- **局在・アクセス性検証（最重要）**: **非透過処理（live-cell non-permeabilized）vs 透過処理（permeabilized）フローサイトメトリー** による細胞外ドメイン結合確認（アイソタイプ対照必須）。
  - `PRAME`: 通常の膜結合型抗エピトープ抗体 vs HLA 提示ペプチド（pHLA）依存性の区別。
  - `ADAM12`: がん細胞 vs CAF でのタンパク質発現強度・膜局在の直接比較（ストローマ標的 ADC/CAR-T の妥当性評価）。
  - `CD276`（ベンチマーク）および追加候補（`FZD10` / `CD70` / `NECTIN3` 等）。
- **ADC 内在化アッセイ**: pHrodo 標識抗体を用いた 0 / 2 / 6 / 24 時間の内在化・リソソーム移行評価。

### Go / No-Go 判定基準（例）
- **Go**: 非透過処理生細胞でアイソタイプ比 **MFI fold >= 3** の特異的結合、かつ **正常線維芽/上皮細胞比 >= 5**（ADC 候補は 24h 以内に有意な内在化を確認）。
- **No-Go**: 透過処理でのみ陽性（細胞外アクセス不可）、または正常細胞でも同等以上発現。

---

## 参照リポジトリ・再現コマンド
- 解析本体: `https://github.com/rizumita/sarcoma_drug_discovery` (`v0.2.0`)
- 品質監査ツール: `https://github.com/rizumita/cancer_screen_qc` (`v0.1.1`)
- 統合サマリー: [executive_summary_ja.md](executive_summary_ja.md) / [executive_summary_en.md](executive_summary_en.md)
