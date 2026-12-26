# Sarcoma 4-Repository Integrated Drug Discovery Portfolio — Executive Summary

> **Research Use Only Disclaimer**: This document summarizes reproducible, **hypothesis-generating** computational analyses built on public 2D cancer cell-line screens, patient transcriptomes, normal-tissue reference atlases, and literature/FDA-label PK parameters. It is **not** medical advice, clinical guidance, or proof of clinical efficacy or normal-organ safety, and must **not** be used for diagnosis, patient care, dosing decisions, or regulatory submissions.

---

## 1. Portfolio Architecture & Quality Assurance (4 Repositories, 220 Automated Tests)

| Repository | Scope & Public Datasets | Key Deliverables | Automated Tests | License |
| :--- | :--- | :--- | :---: | :---: |
| **`sarcoma_drug_discovery`** | DepMap 24Q4, PRISM 24Q2/19Q4, CTRP v2, GDSC1/2, TCGA-SARC, TARGET-OS, GTEx v10, HPA, public scRNA-seq (`GSE131309` / `GSE152048`) | Target/drug discovery, Phase 3A/3B, Tracks A/C, Pillar 1 organ-window & surfaceome screen, `scrna_dissection` | **140** passed (20 existing seaborn warnings only) | MIT |
| **`sarcoma_rna_classifier`** | 290-gene panel, stateless per-sample normalization (`zscore` / `rank`), L2 multinomial logreg subtype classifier & OOD detector (TCGA-SARC + TARGET-OS → DepMap / GEO zero-shot) | Internal CV, DepMap transfer, 4-cohort NCBI GEO external patient validation | **17** passed (**0** warnings) | MIT |
| **`sarcoma_qsp_simulator`** | Clinical PK/PD Simeoni 4-compartment tumor ODE & reference combinations (Pillar 2), 5-state ferroptosis ODE (Pillar 3), independent Phase 2 sizing grid | 10-drug PTA, Bliss/Loewe reference combos, 5-fold OOF calibration, `η` sweep, exact Simon 2-stage | **28** tests collected | MIT |
| **`cancer_screen_qc`** (`v0.1.0`) | Pan-cancer cell-line & drug-screen QC audit CLI (lineage–fusion, cross-dataset drift/duplicates, curve sanity, cohort overlap) | `qc_summary.json`, 2 community report drafts (**manual review required**) | **35** passed (**0** warnings) | MIT |

- Public status: `sarcoma_drug_discovery` is public (`https://github.com/rizumita/sarcoma_drug_discovery`); `cancer_screen_qc` `v0.1.0` is release-ready (visibility change left as a manual step). All summary JSON files are strict RFC 8259 JSON with SHA-256 input provenance, zero `inf` values in CSV outputs, and zero PII.

---

## 2. Core Biology & Repurposing Hypotheses

### 2.1 `GPX4*` / Selenocysteine Biosynthesis & Fe-S Axis (CE Gap + CTRP v2 + Organ Risk)
- **Context**: `GPX4`/ferroptosis vulnerability in high-mesenchymal tumors is an established paradigm (Viswanathan et al., *Nature* 2017). Our contribution is quantifying (1) the **DepMap 24Q4 Common Essential (CE) exclusion gap**, (2) **absence of direct `GPX4` inhibitors in PRISM 24Q2**, (3) **independent compound validation in CTRP v2 with confounder & Ewing-excluded sensitivity checks**, and (4) **normal-organ risk contrast via GTEx v10 + HPA**.
- **Pan-Sarcoma (`n = 82` vs `898` non-sarcoma solid tumors)**: `Selenoproteins & Thioredoxin Redox` leads curated pathways (`MWU FDR = 3.78e-4`, `HC3 p = 1.35e-9`). `GPX4*` (excluded by standard CE filtering) averages `-1.19` in sarcoma vs `-0.77` in controls (`diff = -0.423`, `p = 9.57e-8`, `HC3 full p = 5.13e-4`). Subtype heterogeneity is notable: Ewing `-1.57`, UPS `-1.32`, SS `-1.04`, OS `-1.03`, LPS `-0.96`, whereas **RMS is `-0.80`** (close to control `-0.77`).
- **Ewing-excluded sensitivity (`n = 56`, 10-gene panel BH-FDR)**: `GPX4*` (`-0.246`, `Welch p = 1.09e-4`, `HC3 p = 0.005`), `PSTK` (`-0.267`, `p = 9.57e-8`, `HC3 p = 1.25e-4`), `FXN` (`-0.274`, `p = 2.36e-7`, `HC3 p = 3.98e-5`), `SEPSECS` (`-0.259`, `p = 9.64e-5`, `HC3 p = 0.012`), `TXNRD1` (`-0.252`, `p = 1.75e-5`, `HC3 p = 0.022`), and `ZEB2` (`-0.216`, `p = 2.48e-5`, `HC3 p = 3.34e-5`) retain significance after full adjustment (`GLRX3` attenuates: `HC3 p = 0.092`).
- **CTRP v2 validation (direct `GPX4` inhibitors absent from PRISM 24Q2)**: `RSL3` (Pan `n = 26`, `AUC diff = -0.142 [-0.212, -0.072]`, `p = 2.84e-4`, panel `FDR = 0.002`, `HC3 p = 0.032`; Ewing-excl `n = 21`: `-0.126`, `p = 0.005`, `FDR = 0.019`), `ML210` (Pan `n = 23`: `-0.129`, `FDR = 0.003`), `ML162` (Pan `n = 25`: `-0.094`, `FDR = 0.002`), and `ERASTIN` (Pan `n = 25`: `-0.097`, `FDR = 0.003`; strict non-PRISM independent `n = 5`: `-0.103`, `p = 0.013`, `FDR = 0.053`). Non-PRISM independent subsets for `RSL3`/`ML210`/`ML162` (`n = 4–5`) are underpowered; `FLUVASTATIN` did not replicate.
- **Normal-organ risk contrast (Pillar 1: GTEx v10 + HPA)**: **`GPX4`** is **`High_Vital_Organ_Risk`** (max **`317.31 TPM`** in `Nerve_Tibial`, vital median `229.08 TPM`, hepatocyte `177.28`, islets `171.97`, HPA IHC `Medium`/`Enhanced`). By contrast, upstream selenocysteine-biosynthesis genes **`PSTK`** (max **`4.78 TPM`** `Brain_Spinal_cord_cervical_c-1`, IHC `Medium`/`Approved`) and **`SEPSECS`** (max **`13.09 TPM`** `Liver`, hepatocyte `16.12`, IHC `missing`/`unmeasured`) are **`Moderate_Caution`** (missing IHC is **never** treated as safe). Note: low bulk RNA does not guarantee safety — biallelic `FXN` loss causes Friedreich's ataxia despite `3.07 TPM` max GTEx RNA.

### 2.2 Ewing Sarcoma Positive Controls, GDSC2 Independent Validation & `TRIFLURIDINE` Confounder
- **Known drivers**: `FLI1` ranks **#3 / 16,393** in Ewing (`mean_diff = -0.958`, `FDR = 7.12e-5`); `PAX3`/`FOXO1` are FP-RMS selective.
- **PRISM Secondary overlap**: Ewing Secondary lines overlap **100%** with Primary (intra-line dose-response confirmation, **not** independent replication). `NIRAPARIB` (`IC50 = 0.47 µM`, `BH-FDR = 0.026`) and `TOPOTECAN` (`0.0090 µM`, `BH-FDR = 0.047`) pass `sec_fdr_validated = True`; `TALAZOPARIB` (`0.022 µM`, `454.2x`, `BH-FDR = 0.123`) and `MELPHALAN` (`0.91 µM`, `BH-FDR = 0.146`) pass nominal criteria only; `METHOTREXATE` fails. `OLAPARIB` is `>10 µM` Inactive in Pan-Sarcoma Secondary.
- **GDSC2 strict non-PRISM independent Ewing lines (`n = 14–16`, patient-siblings excluded)**: All 5 drugs replicate — **`TALAZOPARIB`** (`n = 16`, `-0.365`, `p = 4.25e-5`, `FDR = 1.21e-4`, `IC50 = 0.26 µM`), **`TOPOTECAN`** (`n = 14`, `-0.213`, `p = 4.77e-4`, `FDR = 5.97e-4`, `0.15 µM`), **`METHOTREXATE`** (`n = 14`, `-0.222`, `p = 0.003`, `FDR = 0.003`, `0.06 µM`), **`NIRAPARIB`** (`n = 15`, `-0.134`, `p = 1.21e-4`, `FDR = 2.01e-4`, `5.28 µM`), and **`OLAPARIB`** (`n = 16`, `-0.115`, `p = 4.84e-5`, `FDR = 1.21e-4`, `8.15 µM`).
- **`TRIFLURIDINE` (requires tipiracil co-formulation / Lonsurf)**: Primary `n = 12`, `diff = -1.377`, `FDR = 1.63e-4`, `HC3 p = 2.39e-7`; Secondary `n = 5` (5/5 overlap) `IC50 = 0.205 µM` (`2.2x`, `Welch p = 0.021`, `BH-FDR = 0.188`, not validated). Apparent pan-sarcoma `SLFN11` correlation (`n = 25`, `ρ = -0.678`, `p = 1.98e-4`) **collapses upon Ewing stratification** (Ewing `n = 11`: `ρ = -0.109`, `p = 0.750`; non-Ewing `n = 14`: `ρ = -0.240`, `p = 0.409`; subtype-adjusted `p = 0.597`), indicating likely Ewing subtype confounding. Absent from CTRP v2 and GDSC1/2. QSP models incorporate FDA §12.3 accumulation and dual-`fu` uncertainty (Section 5).

### 2.3 RMS, Patient Cohorts (TCGA-SARC / TARGET-OS) & Synthetic Lethality (Track A)
- **RMS `EMC2`/`MMGT1`**: Significant in combined RMS (`n = 12`; `EMC2` `FDR = 0.023`, `HC3 p = 3.36e-6`; `MMGT1` `FDR = 0.030`, `HC3 p = 1.52e-6`); FP-RMS (`n = 7`) vs FN-RMS (`n = 5`) subsets align directionally but remain exploratory.
- **TCGA-SARC (Phase 3B, adult STS `n = 251`, excludes Ewing/RMS/OS)**: All 11 signatures vary across subtypes (`KW FDR = 2.07e-12–0.014`). `proliferation_score` predicts worse PFS (`adj HR = 1.43`, `FDR = 0.006`), whereas `seleno_core` (OS `HR = 1.00`, `p = 0.991`) and `GPX4` (`HR = 0.86`, `p = 0.229`) are **not** independent prognostic factors. Bulk tumor purity confounds signatures (`GPX4`–macrophage `β = 0.41`; `mesenchymal_emt`–CAF `β = 0.64`).
- **TARGET-OS (Track C, pediatric/AYA OS `n = 88`, median `14.48 yr`, `<18 yr: 68/87`)**: cBioPortal omits follow-up times for all `57` living patients (`n_censored = 0`), so **OS survival models are intentionally suppressed**. Across 94 shared genes, median expression correlates with QC-excluded DepMap OS lines (`n = 23`, `ρ = 0.7028`, `p = 2.90e-15`).
- **Track A (`sl_resistance`)**: 4/4 genetic positive controls align unadjusted (`RB1_loss→CDK4 p = 1.40e-7`, `adj p = 0.018`); `MDM2_amp`/`CDK4_amp` overlap (`Jaccard = 0.4286`). Resistance expression markers (`TRIFLURIDINE–ZEB1 ρ = 0.79`; `TALAZOPARIB/TOPOTECAN–SLFN11 ρ = -0.76/-0.75`) yield minimum subtype-adjusted `FDR = 0.0569`.

---

## 3. Normal-Organ Safety, ADC/CAR-T Primary Screen & scRNA-seq Compartment Dissection

### 3.1 Pillar 1: GTEx v10 + Strict HPA Surfaceome
- **Universe & strict gating**: GTEx v10 (`57,853 × 68` tissues/cell types) + strict HPA surfaceome (**`6,647` genes**: `1,957` `validated_plasma_membrane`, `4,690` `predicted_membrane_only`; **`293` HPA `Uncertain` PM genes strictly excluded**). Clinical positive-control recovery: **`20/23` (`87.0%`)** (not in strict HPA membrane set: `B4GALNT1, FAP, GPC2`).
- **Primary computational screen** (`256` reported candidates, `161` patient-measured; **all** carry `extracellular_access_verified = False`):
  - **`adc_primary_screen_pass = 20`** (`3` patient-unmeasured, `11` IHC-unmeasured; `putative_tumor_intrinsic` examples: `CD70`, `OPN3`, `FAS`, `NECTIN3`, `PIGW`, `SLC38A6`).
  - **`cart_primary_screen_pass = 1`** (**`ADAM12`**, `caf_stroma_enriched`, TCGA `ρ_CAF = 0.66`).
  - **`cart_tumor_intrinsic_screen_pass = 0`**.
- **Excluded / caveated noncanonical proteins**: **`CEP55`** and **`SOX11`** (HPA `Uncertain`), plus `RAPSN`, `HMMR`, and **`PRAME`** are classed `noncanonical_or_intracellular` (`adc/cart_primary_screen_pass = False`). **`PRAME`** retains an explicit literature epitope caveat (**PubMed 29029482**, peptide-HLA / extracellular epitope report).

### 3.2 New: Public scRNA-seq Malignant-vs-TME Dissection & TME-Stripping Test
- **Patient-level pseudo-bulk design** (summed raw counts → `log2(CP10K+1)`, `n_cells >= 5`, **zero cell-level pseudoreplication**, paired Wilcoxon + within-cohort BH-FDR):
  - `GSE131309_SS_SmartSeq2` (`author_annotated`, `CD45_FACS_sorted`): `6,951` cells, `10` unique patients (`12` specimens collapsed), `40` groups.
  - `GSE131309_SS_10x` (`author_annotated`, `unsorted`): `9,174` cells, `3` patients, `12` groups.
  - `GSE152048_OS_10x` (**`marker_inferred`**, exploratory only, `unsorted`): `31,467` QC-kept cells, `4` patients, `20` groups.
- **Compartment resolution**:
  - **`GPX4` = `shared_malignant_and_tme`** across all 3 cohorts (SS2 Mal `1.28` vs Mac `1.25`, `n = 9`, `p = 0.820`, `FDR = 0.908`; SS 10x `2.59` vs `2.79`, `n = 3`; OS 10x `marker_inferred` `2.61` vs `2.99`, `n = 4`). Explains bulk `GPX4`–macrophage correlation while confirming malignant cells retain high `GPX4` expression.
  - **`ADAM12` = CAF-enriched across all 3 cohorts** (SS2 CAF `0.84` vs Mal `0.58`, `n = 3`, `p = 0.25`, vs Mac `0.03`, `FDR = 0.0156`; SS 10x CAF `0.60` vs Mal `0.09`; OS 10x CAF `0.54` vs Mal `0.43`) — orthogonally corroborating Pillar 1's `caf_stroma_enriched` / `cart_tumor_intrinsic_screen_pass = False`.
  - **Other targets**: **`PRAME`** shows the cleanest malignant-intrinsic signal in SS (SS2 Mal `1.58` vs Mac `0.15`, `FDR = 0.0246`); `CD248`, `CSPG4`, `MCAM`, `GPC3`, `FAP` are CAF/endothelial-enriched; `CD276` is broad across malignant and TME compartments.
- **TME-stripping domain-shift test** (classifier fit on `n = 339` TCGA-SARC + TARGET-OS primary tumors, **zero scRNA exposure**):
  - Smart-seq2 primary patients (`n = 9`, `290` genes, `CD45_FACS_sorted`, mean TME `36.5%`): `p_SS` **`0.020 → 0.518`** (`Δ = +0.498`, `p = 0.00391`, pred SS `0/9 → 6/9`); DepMap SS centroid cosine distance **`0.516 → 0.374`** (`Δ = -0.142`, `p = 0.00391`, **9/9 closer**).
  - Unsorted 10x (`n = 3`, `190` genes, mean TME `9.0%`): `p_SS` **`0.518 → 0.693`** (`Δ = +0.176`, `p = 0.25`, pred SS `2/3 → 3/3`); DepMap SS distance **`0.420 → 0.410`** (`Δ = -0.009`, `p = 0.25`, 3/3 same direction). Smart-seq2 shift magnitude reflects higher TME share from `CD45` sorting.

---

## 4. RNA Subtype Classifier (`sarcoma_rna_classifier`) & New Zero-Shot GEO Validation

- **Internal benchmarks** (290-gene panel, stateless per-sample normalization, L2 logreg `C = 0.1`):
  - **Within-TCGA-SARC 6-subtype CV** (`n = 251`, unconfounded): `acc = 0.725`, `bal_acc = 0.698`, `macro_f1 = 0.701` (`SS F1 = 0.947`, `LMS 0.860`, `DDLPS 0.825`, `MPNST 0.667`, `UPS 0.545`, `MFS 0.364`).
  - **Combined 7-subtype CV** (`n = 339`, **OS platform-confounded** with TARGET-OS): `acc = 0.799`, `bal_acc = 0.742`, `macro_f1 = 0.745`.
  - **DepMap transfer (`n = 63` QC-excl)**: `acc = 0.524`, `bal_acc = 0.486`. `ACH-001275` (labeled OS) predicts **`SS` `p = 0.960`** (`0.961` after `SS18/SSX1/SSX2` ablation), rejected under patient `thr95` (`0.188/0.191`) due to cell-line shift and accepted under DepMap `thr95` (`0.361/0.362`).
- **New: Strict zero-shot NCBI GEO external patient validation** (**zero GEO exposure** during training, scaling, or probe collapsing):

| Task / Cohort | Platform / Scale | `zscore` | `rank` | Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **`GSE21122`** (MSKCC STS) | GPL96 `log2` RMA (`n = 106`, `273/290` genes) | `tcga6` **`acc = 0.868, bal = 0.681, F1 = 0.664`** (0 spillover) | `tcga6` `acc = 0.651, bal = 0.490, F1 = 0.443` (`comb7 0.698`) | `zscore` excels when log2 scale matches |
| **`GSE21050`** (FSG STS) | GPL570 **`linear`→`log2p1`** (`n = 283`, `290/290`) | `tcga6` **`acc = 0.283, bal = 0.376, F1 = 0.457`** (193 spillover) | `tcga6` **`acc = 0.537, bal = 0.611, F1 = 0.608`** (57 spillover) | `rank` resists linear-to-log2 scaling shift |
| **OOD: `GSE21050` vs `GSE17674`** (Ewing/ESFT) | Same GPL570 (`n = 283` vs `44`) | AUROC **`0.925`** (recal ID `94.7%`, OOD rej `68.6%`) | AUROC **`0.971`** (recal ID `93.6%`, OOD rej **`84.5%`**) | Clean unseen-Ewing rejection (strict `n = 32`: `0.971`) |
| **OOD: `GSE21050` vs `GSE108022`** (RMS) | GPL570 vs RNA-seq (**confounded**, `n = 283` vs `96`) | AUROC `0.803` (recal rej `35.0%`) | AUROC **`0.888`** (recal rej `60.0%`) | Residual cross-platform shift |
| **OOD: RNA-seq OOF vs `GSE108022`** (RMS) | Same bulk RNA-seq (`n = 339` vs `96`, raw thr) | AUROC **`0.997`** (ID `95.3%`, rej **`100.0%`**) | AUROC **`0.997`** (ID `95.0%`, rej **`100.0%`**) | Perfect raw-threshold separation within modality |

- **Raw vs recalibrated OOD**: Applying raw TCGA RNA-seq 95% thresholds (`zscore 0.188`, `rank 0.046`) directly to `GSE21050` microarrays yields **`0.0%` ID acceptance** (domain shift). Within-GEO 5-fold held-out recalibration (`zscore 0.394`, `rank 0.084`) restores `~93.6–94.7%` ID TPR while retaining strong OOD rejection.

---

## 5. Clinical PK/PD & Ferroptosis QSP Simulator (`sarcoma_qsp_simulator`)

- **Pillar 2 (56-day, 1,000-trial MC PTA)**:
  - **`DOXORUBICIN` (2-compartment IV)**: Calibrated to FDA CL/AUC (`3.35 µM·h` vs label `2.27–5.68 µM·h`), yielding **`0.0%` Pan-Sarcoma stasis PTA** — an honest limitation showing that a plasma-only Hill model cannot capture anthracycline intracellular uptake and nuclear DNA-intercalation retention.
  - **`TRIFLURIDINE` (FDA §12.3 accumulation + dual-`fu`)**: `cmax_accum_ratio = 2.000`, `auc0_12_accum_ratio = 3.003`. Pan-Sarcoma stasis PTA spans **`80.1%` (`fu = 0.04` upper)** to **`21.2%` (`fu = 0.01` conservative)**; Ewing `98.4%` vs `42.9%`.
  - **PARPi & reference combos**: `OLAPARIB` Pan `38.9%` (Ewing `76.0%`; excluding 34 extrapolated curves inflates Pan to `96.5%` via selection bias), `NIRAPARIB` `29.2%` (`57.9%`), `TALAZOPARIB` `21.8%` (`38.9%`). Combination tables are Bliss/Loewe reference predictions (synergy unverified).
- **Pillar 3 (5-state ferroptosis ODE — OOF predictive performance unestablished)**:
  - `339` patient tumors (9/12 core genes measured; `TFRC, FTH1, ACSL4` missing → neutral `z = 0`).
  - Strict 5-fold OOF CV: `GPX4_Chronos` (`n = 72`, `2/5` converged) raw ODE `ρ = +0.106` vs best single gene `FTH1` `+0.203` and Ridge `+0.197`; `CTRPv2_RSL3_AUC` (`n = 25`, `2/5`) `+0.383` vs Ridge `+0.229`, best-single `+0.021`; `ML162` `+0.243` (Ridge `+0.217`); `ML210` `+0.011` (Ridge `+0.251`); `ERASTIN` `-0.063` (Ridge `+0.371`).
  - **`η_fsp1` sensitivity sweep (`High_AIFM2_Q4`, `n = 85`, `eta_gpx4 = 0.88`, `converged_folds_mean [1,4]`)**: `GPX4i`-resistant rescue rate drops steeply with weaker FSP1 inhibition — `0.0%` (`η_fsp1 = 0.00`) → `33.3%` (`0.40`) → `59.3%` (`0.60`) → `88.9%` (`0.75`) → **`98.8%`** (`0.88`, `V_0`-norm Bliss excess `0.559`), carrying dual organ risks (`GPX4`: `High_Vital_Organ_Risk`; `AIFM2`: `Moderate_Caution`, IHC unmeasured).
- **Independent Phase 2 sizing grid** (decoupled from ODE; one-sided `α = 0.05` two-arm & exact exhaustive Simon 2-stage Optimal `α = 0.10, power = 0.80` vs SOC `p0 = 0.15`): `p1 = 0.30` (`19/3, 39/8`, `EN = 25.32`), `0.35` (`9/1, 23/5`, `14.61`), `0.40` (`7/1, 18/4`, `10.12`), `0.50` (`4/0, 8/2`, `5.91`), `0.55` (`3/0, 7/2`, `4.54`).

---

## 6. `cancer_screen_qc` `v0.1.0` & Ready-to-Review Community Reports

Audited **`1,671,464` curves** (`1,647,267` evaluated; `885,886` flagged = `53.78%`) and **`2,105` DepMap models** (`1,670` with filtered fusions), producing two copy-paste-ready drafts requiring **manual human review before posting**:

1. **Lineage–fusion concordance (`docs/community_reports/depmap_lineage_fusion_report.md`)**:
   - **2 high-severity `lineage_mismatch`**: **`ACH-001275`** (`OSA 1777`, registered OS carrying **`SS18::SSX2` `FFPM = 8.7436`**; existing `PublicComments` notes historical `SYO1` mix-up; excluding it removes `SS18/BRD9/SMARCA4` bias while preserving OS `PSTK`/`FXN` signal) and **`ACH-002047`** (`HIRS-BM`, registered UCS carrying **`PAX3::FOXO1` `FFPM = 0.474`**; framed neutrally for manual review).
   - **3 medium `unusual_fusion_context`**: `EML4::ALK` in `C10`, `HS-PSS`, `SNU-324`; plus `1` `expected_fusion_absent` (`ACH-001274` / `SW982`).
2. **Dose-response curve sanity (`docs/community_reports/prism_dose_response_qc_report.md`)**:
   - **PRISM Secondary 19Q4** (`701,004` curves): **`192,155`** negative slopes (`165,195` reversed asymptotes), `3,049` finite `IC50` → **`2,993` STR-passed** (`2,981` `>0`, `12` `==0`) and **`56` STR-failed**.
   - **CTRP v2** (`395,263` curves): **`65`** negative slopes, **`20,907`** zero slopes, STR **`not_available = 395,263`** (never counted as `passed`).
   - **GDSC1 / GDSC2**: **`203,105`** (`60.96%`) and **`174,545`** (`72.12%`) out-of-range `IC50`s (expected extrapolations; censor to tested bounds).
   - Cross-dataset: `163` patient-duplicate clusters (`359` models), `25` annotation drifts, `47` unmapped models; 6 clean-data filter rules provided. Sanger Cell Model Passports loader is planned for `v0.2`.

---

## 7. Key Limitations, Disclaimers & Reproduction

- **Limitations**: 2D cell lines miss prodrug activation and normal-organ toxicity; bulk RNA-seq (TCGA-SARC / TARGET-OS) suffers tumor-purity confounding; pediatric/AYA bulk data covers OS only; TARGET-OS lacks living follow-up times (`n_censored = 0`); `GSE152048` is `marker_inferred` and `n = 3–4` scRNA contrasts have low power; QSP `DOXORUBICIN` is plasma-only and ferroptosis ODE OOF performance is unestablished; all ADC/CAR-T hits have `extracellular_access_verified = False`; ChEMBL auto-matched FDA status is `unchecked` for select agents (e.g., `TOPOTECAN`) — verify against official FDA/PMDA labels.
- **Reproduction commands** (run inside each repo root):
  - `sarcoma_drug_discovery`: `uv sync && uv run sarcoma-pipeline --config config.yaml` (e.g., `--steps scrna_dissection report`, `--steps therapeutic_window report`, `--steps external_val report`, `--steps patient_cohort report`, `--steps pediatric_cohort report`, `--steps sl_resistance report`) | tests: `.venv/bin/pytest -q`
  - `sarcoma_rna_classifier`: `.venv/bin/sarcoma-rna-clf evaluate ...` & `external-geo ...` | tests: `.venv/bin/pytest -v`
  - `sarcoma_qsp_simulator`: `sarcoma-qsp run-all --discovery-dir <path> --output-dir results` | tests: `.venv/bin/pytest -v`
  - `cancer_screen_qc`: `uv run cancer-screen-qc audit --depmap-model ... --depmap-fusions ... --prism-secondary ... --gdsc ... --ctrp ... --out results/` | tests: `.venv/bin/pytest -v`
- **Licensing & attribution**: All source code is MIT-licensed. External datasets (DepMap, PRISM, CTRP v2/ORCESTRA, GDSC, TCGA-SARC, TARGET-OS, GTEx v10, HPA [CC BY-SA], NCBI GEO `GSE21122`/`GSE21050`/`GSE17674`/`GSE108022`/`GSE131309`/`GSE152048`) remain subject to their respective provider licenses; `KEGG DRUG API` (academic/non-commercial only) is disabled by default.

*Japanese summary: [docs/executive_summary_ja.md](executive_summary_ja.md)*
