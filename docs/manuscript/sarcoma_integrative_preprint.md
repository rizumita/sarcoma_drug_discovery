# Integrative Multi-Omics, Single-Cell Compartment Dissection, and Zero-Shot External Patient Validation Clarify Therapeutic Vulnerabilities and Modeling Boundaries in Sarcoma

**Target Format**: Preprint Manuscript (*bioRxiv* IMRaD)  
**Version**: Working Draft (`sarcoma-drug-discovery v0.2.0` portfolio) | **Research Use Only**

**Authors**: Ryoichi Izumita  
**Correspondence**: *(to be added prior to submission)*

> **Research Use Only**: All analyses use publicly available, de-identified cancer cell-line, patient-tumor, and normal-tissue datasets for computational hypothesis generation. Outputs do not establish clinical efficacy, normal-organ safety, or dosing guidance and must not be used for medical decisions.

---

## Abstract

**Background**: Sarcomas comprise >70 rare, molecularly heterogeneous bone and soft-tissue malignancies with limited targeted options. Computational screens using DepMap and PRISM are powerful for repurposing, yet frequently suffer from common-essential (CE) target masking, same-patient cell-line overlap, bulk tumor-purity confounding, unquantified normal-organ risk, and unvalidated domain transfer from patient tumors to 2D cell lines.

**Methods**: We integrated four reproducible MIT-licensed Python packages (`220` automated tests): (1) **`sarcoma_drug_discovery` (`v0.2.0`)** combining DepMap Public 24Q4 CRISPR/omics, PRISM 24Q2/19Q4, independent CTRP v2 and GDSC1/GDSC2 screens, TCGA-SARC (`n = 251`), TARGET-OS (`n = 88`), GTEx v10 (`68` tissues/cell types), Human Protein Atlas (HPA), and public scRNA-seq (`GSE131309` synovial sarcoma, `GSE152048` osteosarcoma) analyzed strictly via patient-level pseudo-bulk; (2) **`sarcoma_rna_classifier`** applying stateless per-sample normalization and L2 multinomial logistic regression across `290` curated genes with zero-shot validation on four independent NCBI GEO patient cohorts (`n = 529`); (3) **`sarcoma_qsp_simulator`** implementing 2-compartment clinical PK/PD, Simeoni tumor-growth ODEs, and a 5-state ferroptosis ODE with strict 5-fold out-of-fold (OOF) baseline benchmarking; and (4) **`cancer_screen_qc` (`v0.1.1`)** auditing `1,671,464` dose-response curves and `2,105` DepMap models.

**Results**: Re-identifying known drivers (`FLI1` rank #3/16,393 in Ewing; `PAX3`/`FOXO1` in FP-RMS) validated the workflow while uncovering the CE exclusion gap masking **`GPX4*`** and selenocysteine biosynthesis (`PSTK`, `SEPSECS`, `FXN`). These dependencies persisted after Ewing exclusion (`n = 56`, `GPX4` `HC3 p = 0.005`) and replicated chemically in independent CTRP v2 (`RSL3`, `ML210`, `ML162`, `ERASTIN`), yet GTEx v10 revealed severe normal-organ risk for `GPX4` (`317.31 TPM` `Nerve_Tibial`, `High_Vital_Organ_Risk`) versus lower RNA expression for `PSTK` (`4.78 TPM`) and `SEPSECS` (`13.09 TPM`, IHC unmeasured). Independent GDSC2 Ewing lines (`n = 14–16`) replicated all five DNA-repair/antimetabolite hits (`TALAZOPARIB`, `TOPOTECAN`, `METHOTREXATE`, `NIRAPARIB`, `OLAPARIB`). Conversely, `TRIFLURIDINE`'s pan-sarcoma `SLFN11` correlation (`ρ = -0.678`) collapsed within Ewing (`p = 0.750`, adjusted `p = 0.597`) and all `5/5` Secondary Ewing lines overlapped Primary. Strict HPA surfaceome gating (`293` `Uncertain` PM entries excluded) yielded `adc_primary_screen_pass = 20`, `cart_primary_screen_pass = 1` (`ADAM12`), and **`cart_tumor_intrinsic_screen_pass = 0`**. Patient-level scRNA-seq orthogonally resolved `GPX4` as **`shared_malignant_and_tme`** (SS2 Mal `1.28` vs Mac `1.25`, `p = 0.820`), **`ADAM12`** as CAF-enriched across all three cohorts, and **`PRAME`** as the cleanest malignant-intrinsic SS antigen (SS2 Mal `1.58` vs Mac `0.15`, `FDR = 0.025`). Crucially, in-silico **TME stripping** of `GSE131309` Smart-seq2 tumors (`n = 9`, mean TME `36.5%`) shifted predicted `p_SS` from **`0.020` to `0.518`** (`p = 0.00391`, `0/9 → 6/9`) and moved **`9/9`** patients closer to DepMap SS cell lines (`0.516 → 0.374`, `p = 0.00391`), directly linking TME admixture to tumor-to-cell-line domain shift. Zero-shot GEO validation achieved **`86.8%`** accuracy on `GSE21122` (`zscore`, `n = 106`), demonstrated rank-normalization superiority under linear-to-log2 shift on `GSE21050` (`53.7%` / `BalAcc 0.611` vs `zscore 28.3%`, `n = 283`), and rejected unseen Ewing patients (`AUROC = 0.971`). Finally, QSP auditing transparently demonstrated failure modes: plasma-only 2-compartment `DOXORUBICIN` (`AUC = 3.35 µM·h`, `0.0%` stasis PTA) cannot model nuclear DNA retention, and ferroptosis ODE OOF predictive performance remains **unestablished** against simple linear baselines.

**Conclusions**: Pairing multi-omics discovery with falsification-first QC, normal-organ windows, patient-level scRNA-seq dissection, zero-shot external validation, and honest QSP boundaries yields a rigorous, reproducible shortlist for wet-lab testing rather than overstated in-silico claims.

---

## 1. Introduction

Sarcomas represent a diverse group of mesenchymal malignancies with high unmet clinical need and comparatively sparse preclinical models. Public functional genomics and drug-screening resources—DepMap, PRISM, CTRP v2, and GDSC—provide unprecedented opportunities for rare-cancer target discovery and repurposing. Yet computational discovery pipelines frequently produce brittle hypotheses because of five systemic pitfalls:

1. **Common-essential (CE) masking and compound blind spots**: Standard filtering drops pan-essential dependencies that still exhibit strong lineage selectivity, and PRISM 24Q2 omits certain direct tool inhibitors (e.g., direct `GPX4` covalent inhibitors).
2. **Hidden validation non-independence**: Re-screening identical cell lines (or same-patient sibling lines) across secondary or external screens is easily mistaken for independent replication.
3. **Confounding by subtype, proliferation, and bulk purity**: Bulk tumor RNA-seq mixtures of malignant, stromal/CAF, and immune cells distort both biomarker correlations and cell-surface target nomination.
4. **Missing normal-organ and topology context**: High tumor mRNA expression alone does not establish an ADC/CAR-T therapeutic window or confirm extracellular epitope accessibility.
5. **Overstated domain transfer and mechanistic models**: Models trained on patient tumors degrade on 2D cell lines and external microarrays, and mechanistic ODEs can appear convincing without strict out-of-fold baseline comparisons and parameter-sensitivity sweeps.

Here we integrate four open, test-verified Python repositories to systematically address—and explicitly report—both positive discoveries and falsified/negative results across sarcoma target discovery, safety assessment, single-cell dissection, external patient classification, and QSP modeling.

---

## 2. Methods

### 2.1 Functional Genomics, Repurposing, and External Validation (`sarcoma_drug_discovery`)
DepMap Public 24Q4 CRISPR Chronos, transcriptomics (`log2(TPM+1)`), mutations, copy number, and filtered RNA fusions were deduplicated by `PatientID` (`n = 82` sarcoma vs `n = 898` non-sarcoma solid tumor controls in CRISPR; `n = 51` vs `713` in PRISM 24Q2). Differential dependency and drug-sensitivity tests used Welch's *t*-test with Benjamini–Hochberg FDR (supplemented by Mann–Whitney U) and **HC3 heteroskedasticity-consistent OLS** adjusting for growth pattern, expression-based proliferation score, age group, and sex. Secondary PRISM 19Q4 validation tracked both cell-line overlap with Primary and strict separation of nominal (`sec_validated`) vs BH-FDR (`sec_fdr_validated`) criteria. External validation in **CTRP v2** (ORCESTRA `CTRPv2.rds`) and **GDSC1/GDSC2** (Release 8.5) defined PRISM independence strictly using **pre-deduplication** PRISM `ModelID`s (`919`) plus same-`PatientID` siblings (`1,015`).

### 2.2 Adult and Pediatric Patient Cohorts & Track A Synthetic Lethality
**TCGA-SARC PanCancer Atlas 2018** (`n = 251` adult STS after excluding `2` Desmoid samples) and **TARGET-OS (`os_target_gdc`, `n = 88` pediatric/AYA osteosarcoma)** were fetched deterministically (`gzip/tar mtime = 0`) from the official cBioPortal REST API. Age in TARGET-OS was recovered from `-DAYS_TO_BIRTH / 365.25` (median `14.48 yr`, `<18 yr: 68/87`). Survival analyses required BOTH `n_censored >= 5` AND `living_time_completeness >= 0.5` with status-specific time fallback. Track A (`sl_resistance`) evaluated genetic alterations (`6/7` meeting `n_alt >= 4`; `ATRX` skipped at `n_alt = 1`), exported `100%` of adjusted-significant hits with `selection_reason`, computed `max_leverage` and `small_sample_hc3_warning`, and tracked `ACH-001275` QC-excluded sensitivity.

### 2.3 Normal-Organ Therapeutic Window & Strict HPA Surfaceome (Pillar 1)
Normal-organ expression used **GTEx v10** median TPM (`57,853` genes × `68` tissues/cell types, incl. vital organs and liver/pancreas cell-type columns) paired with **Human Protein Atlas** (`proteinatlas.tsv.zip`, `normal_ihc_data.tsv.zip`, `subcellular_location.tsv.zip`). Raw TCGA RSEM and GTEx TPM values were **never subtracted**; GTEx comparisons used matched `log2(TPM+1)` pseudocount ratios (`log2_tpm_p1_diff`) for TARGET-OS/DepMap and within-cohort enrichment for TCGA-SARC. HPA `Uncertain` plasma-membrane entries were strictly excluded from `validated_plasma_membrane`. Missing or partial vital-organ IHC (`<6` organs or lacking any of `{Brain, Heart, Kidney, Liver, Lung}`) was **never** treated as safe/`Favorable`. Computational primary-screen flags (`adc_primary_screen_pass`, `cart_primary_screen_pass`, `cart_tumor_intrinsic_screen_pass`) remained strictly distinct from experimental extracellular accessibility (`extracellular_access_verified = False`).

### 2.4 Patient-Level scRNA-seq Dissection & TME-Stripping
We analyzed **`GSE131309`** synovial sarcoma (Jerby-Arnon *Nat Med* 2021; author-annotated `Smart-seq2` `CD45` FACS-sorted `6,951` cells / `10` unique patients from `12` specimens, and unsorted `10x` `9,174` cells / `3` patients) and **`GSE152048`** primary osteosarcoma (Zhou *Nat Commun* 2020; unsorted `10x` `BC2/BC3/BC16/BC21`, `31,467` QC-kept cells / `4` patients; **marker-inferred**, exploratory only). To eliminate **cell-level pseudoreplication**, raw counts were summed per **`patient × cell_type`** (`n_cells >= 5`), normalized to `log2(CP10K+1)`, and tested across paired patients via Wilcoxon signed-rank with within-cohort BH-FDR. For `GSE131309` tumors with `>= 10` both malignant and TME cells, paired **Full-Tumor** vs **Malignant-Only** pseudo-bulks were scored with a TCGA-SARC + TARGET-OS trained (`n = 339`, zero scRNA exposure) stateless per-sample z-score L2 multinomial logistic regression model (`C = 0.1`) and compared against DepMap SS cell lines (`n = 6`).

### 2.5 Stateless RNA Subtype Classifier & Zero-Shot GEO External Validation
`sarcoma_rna_classifier` trains an uncalibrated L2 multinomial logistic regression model (`class_weight="balanced"`, `C = 0.1`) over `290` curated sarcoma genes using stateless within-sample normalization (`zscore` or `rank`), strict inference feature-order alignment (`_align_features`), and **true nested outer-5 × inner-4 CV** for patient OOD thresholds (`centroid_cosine_dist`). Zero-shot external validation evaluated **`GSE21122`** (MSKCC, GPL96 `log2` RMA, `n = 106` target STS, `273/290` genes), **`GSE21050`** (French Sarcoma Group, GPL570 linear GCRMA/dChip→`log2(x+1)`, `n = 283`, `290/290`), **`GSE17674`** (Ewing/ESFT OOD, GPL570 `log2` RMA, `n = 44`), and **`GSE108022`** (RMS OOD, bulk RNA-seq counts→CPM→`log2(x+1)`, `n = 96` unique tumors after excluding `5` normal muscle and `5` technical replicates). Normal tissues and non-target subtypes were excluded via explicit audit tables. Training used **zero GEO samples**.

### 2.6 Clinical PK/PD & Ferroptosis QSP Simulator (`sarcoma_qsp_simulator`)
Pillar 2 implemented analytical superposition and ODE multi-dose PK—including `two_compartment_iv` bi-exponential infusion calibrated simultaneously to `Cmax` and FDA-label AUC (e.g., `DOXORUBICIN` `3.35 µM·h` vs label `2.27–5.68 µM·h`) and `TRIFLURIDINE` FDA §12.3 repeat-dose accumulation (`Cmax 2.000×`, `AUC₀₋₁₂ 3.003×`) with dual `fu` bounds (`0.04` upper / `0.01` conservative)—coupled to a Simeoni (2004) 4-compartment transit tumor-growth ODE, distribution-phase-refined AUC integration (`scipy.integrate.trapezoid`), fail-closed PRISM/GDSC2 QC, in-range-only `IC50` sensitivity, and 1,000-trial Monte Carlo PTA. Pillar 3 implemented a 5-state ferroptosis ODE (`GSH`, `GPX4`, `LIP`, `LipidOOH`, `Viability`) with strict 5-fold OOF CV against three train-only baselines (`train_mean`, `best_single_gene`, `ridge_12gene`), `V_0`-normalized Bliss excess, `eta_fsp1`/`eta_gpx4` sensitivity sweeps, converged-only primary weights, and an **independent** Phase 2 reference sizing grid (one-sided `α = 0.05` two-arm and exact exhaustive Simon 2-stage Optimal `α = 0.10, power = 0.80`).

---

## 3. Results

### 3.1 Positive Controls, the `GPX4*` Common-Essential Gap, and CTRP v2 Replication
Known drivers validated the CRISPR pipeline (`FLI1` rank **#3/16,393** in Ewing, `diff = -0.958`, `FDR = 7.12e-5`; `PAX3`/`FOXO1` in FP-RMS). Bypassing CE exclusion surfaced **`Selenoproteins & Thioredoxin Redox`** as the leading Pan-Sarcoma pathway (`MWU FDR = 3.78e-4`, `HC3 p = 1.35e-9`). `GPX4*` (`n = 82` vs `898` controls) averaged `-1.19` vs `-0.77` (`diff = -0.423`, `p = 9.57e-8`, `HC3 p = 5.13e-4`), with substantial subtype heterogeneity (Ewing `-1.57`, UPS `-1.32`, SS `-1.04`, OS `-1.03`, LPS `-0.96`, **RMS `-0.80`**). Excluding Ewing (`n = 56`, 10-gene panel FDR) preserved significance across `GPX4*` (`-0.246`, `HC3 p = 0.005`), `PSTK` (`-0.267`, `p = 1.25e-4`), `FXN` (`-0.274`, `p = 3.98e-5`), `SEPSECS` (`-0.259`, `p = 0.012`), `TXNRD1` (`-0.252`, `p = 0.022`), and `ZEB2` (`-0.216`, `p = 3.34e-5`). Direct `GPX4` inhibitors absent from PRISM 24Q2 replicated in **CTRP v2**: `RSL3` (`n = 26`, `AUC diff = -0.142`, `FDR = 0.002`, `HC3 p = 0.032`; Ewing-excluded `n = 21`: `-0.126`, `FDR = 0.019`), `ML210` (`-0.129`, `FDR = 0.003`), `ML162` (`-0.094`, `FDR = 0.002`), and `ERASTIN` (`-0.097`, `FDR = 0.003`; strict non-PRISM independent `n = 5`: `-0.103`, `p = 0.013`).

### 3.2 Ewing Independent GDSC2 Validation and `TRIFLURIDINE` Confounding Audit
All `5/5` PRISM Secondary Ewing lines overlapped Primary (intra-line confirmation only). On **strictly non-PRISM independent Ewing lines in GDSC2 (`n = 14–16`)**, all five evaluated drugs replicated: `TALAZOPARIB` (`-0.365`, `p = 4.25e-5`, `IC50 = 0.26 µM`), `TOPOTECAN` (`-0.213`, `p = 4.77e-4`, `0.15 µM`), `METHOTREXATE` (`-0.222`, `p = 0.003`, `0.06 µM`), `NIRAPARIB` (`-0.134`, `p = 1.21e-4`, `5.28 µM`), and `OLAPARIB` (`-0.115`, `p = 4.84e-5`, `8.15 µM`). Conversely, **`TRIFLURIDINE`** (Primary `n = 12`, `FDR = 1.63e-4`; Secondary `n = 5` `5/5` overlap, `BH-FDR = 0.188`) was absent from CTRP/GDSC, and its apparent pan-sarcoma `SLFN11` correlation (`n = 25`, `ρ = -0.678`, `p = 1.98e-4`) **collapsed upon stratification** (Ewing `n = 11`: `ρ = -0.109`, `p = 0.750`; non-Ewing `n = 14`: `ρ = -0.240`, `p = 0.409`; subtype-adjusted `p = 0.597`).

### 3.3 Patient Cohorts and Track A Exploratory Findings
In **TCGA-SARC** (`n = 251`), all `11` pathway signatures varied by subtype (`KW FDR = 2.07e-12–0.014`); `proliferation_score` predicted worse PFS (`adj HR = 1.43`, `FDR = 0.006`), while `seleno_core` (`OS HR = 1.00`, `p = 0.991`) and `GPX4` (`HR = 0.86`, `p = 0.229`) were **not** independent prognostic factors. `GPX4` correlated strongly with macrophage infiltration (`β = 0.41`). In **TARGET-OS** (`n = 88`, median `14.48 yr`), all `57` living patients lacked follow-up times (`n_censored = 0`), triggering strict suppression of Cox/KM models; across `94` genes, cohort median expression correlated with QC-excluded DepMap OS lines (`n = 23`, `ρ = 0.7028`, `p = 2.90e-15`). In **Track A**, `MDM2_amp`/`CDK4_amp` shared `3/7` lines (`Jaccard = 0.4286`, `small_sample_hc3_warning = True`), and resistance expression markers reached minimum subtype-adjusted `FDR = 0.0569`.

### 3.4 Normal-Organ Safety Windows and Strict HPA Surfaceome Screen
In **GTEx v10 + HPA**, `27/32` key dependencies were `High_Vital_Organ_Risk`, including **`GPX4`** (**`317.31 TPM`** in `Nerve_Tibial`, vital median `229.08 TPM`, hepatocyte `177.28`, islets `171.97`, IHC `Medium`/`Enhanced`). By contrast, upstream **`PSTK`** (`4.78 TPM` max, IHC `Medium`/`Approved`) and **`SEPSECS`** (`13.09 TPM` max, IHC `missing`) scored `Moderate_Caution`. Across **`6,647`** strict HPA surfaceome genes (`1,957` validated PM, `4,690` predicted membrane; **`293` `Uncertain` PM excluded**), `20/23` (`87.0%`) clinical positive controls were recovered. Primary computational screening returned **`adc_primary_screen_pass = 20`** (`3` patient-unmeasured, `11` IHC-unmeasured), **`cart_primary_screen_pass = 1`** (**`ADAM12`**, `caf_stroma_enriched`, `ρ_CAF = 0.66`), and **`cart_tumor_intrinsic_screen_pass = 0`**, with **`extracellular_access_verified = 0`**. `CEP55`/`SOX11` (HPA `Uncertain`), `RAPSN`, `HMMR`, and `PRAME` (retaining PubMed `29029482` literature note) were classified `noncanonical_or_intracellular`.

### 3.5 Single-Cell Malignant-vs-TME Dissection and Direct TME-Stripping Proof

| Gene / Test | `GSE131309` SS Smart-seq2 (`author_annotated`, `CD45` sorted) | `GSE131309` SS 10x (`author_annotated`, unsorted) | `GSE152048` OS 10x (`marker_inferred`, unsorted) | Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **`GPX4`** | Mal `1.28` vs Mac `1.25` (`n=9, p=0.820, FDR=0.908`) | Mal `2.59` vs Mac `2.79` (`n=3`) | Mal `2.61` vs Mac `2.99` (`n=4`) | **`shared_malignant_and_tme`** |
| **`ADAM12`** | CAF `0.84` vs Mal `0.58` (`n=3, p=0.25`) vs Mac `0.03` (`FDR=0.0156`) | CAF `0.60` vs Mal `0.09` (`6.7×`) | CAF `0.54` vs Mal `0.43` | **CAF-enriched (all 3 cohorts)** |
| **`PRAME`** | Mal `1.58` vs Mac `0.15` (`FDR=0.0246`) | Mal `1.01` vs CAF `0.09` / Mac `0.08` | — | **Cleanest malignant-intrinsic SS** |
| **TME stripping (`p_SS`)** | `0.020 → 0.518` (`Δ=+0.498`, `p=0.00391`, `0/9 → 6/9`) | `0.518 → 0.693` (`Δ=+0.176`, `p=0.25`, `2/3 → 3/3`) | n/a | Direct TME-dilution effect |
| **DepMap SS dist** | **`0.516 → 0.374`** (`Δ=-0.142`, `p=0.00391`, **`9/9` closer**) | `0.420 → 0.410` (`Δ=-0.009`, `p=0.25`, `3/3` closer) | n/a | TME explains cell-line shift |

*(Figure reference: `results/scrna_dissection_summary.png`)*

### 3.6 Zero-Shot External GEO Patient Validation and QSP Modeling Boundaries
Internal CV of `sarcoma_rna_classifier` reached `acc = 0.725` (`bal_acc = 0.698`, `macro_f1 = 0.701`) on unconfounded TCGA-SARC 6-subtype (`n = 251`), transferring to DepMap (`n = 63` QC-excl) at `acc = 0.524`. **`ACH-001275`** (labeled OS, carrying `SS18::SSX2`) predicted `SS` (`p = 0.960`, `0.961` after `SS18/SSX1/SSX2` ablation), supporting SS-like expression while remaining rejected under patient `thr95` (`0.188`).

On **zero-shot external GEO patient cohorts (`n = 529`)**:
- **`GSE21122`** (GPL96 `log2` RMA, `n = 106`, `273/290` genes): `tcga6 zscore` achieved **`acc = 0.868`**, `bal_acc = 0.681`, `macro_f1 = 0.664` (`0` spillover); `comb7 rank` reached `0.698`.
- **`GSE21050`** (GPL570 linear→`log2p1`, `n = 283`, `290/290` genes): **`rank` substantially outperformed `zscore`** (`acc = 0.537, bal_acc = 0.611, macro_f1 = 0.608` vs `acc = 0.283, bal_acc = 0.376`), confirming that rank normalization mitigates extreme linear-to-log2 scaling shifts.
- **External patient OOD rejection (`centroid_cosine_dist`, `comb7`)**: **`rank`** achieved `AUROC = 0.971` (`GSE21050` vs `GSE17674` Ewing, `n = 44`), `0.888` (vs `GSE108022` RMS, `n = 96`, cross-platform confounded), and `0.997` (RNA-seq OOF vs RMS). Raw TCGA thresholds accepted `0.0%` of `GSE21050` ID microarrays, whereas within-GEO 5-fold held-out recalibration restored `93.6–94.7%` ID TPR with `84.5%` (`rank`) / `68.6%` (`zscore`) Ewing rejection. *(Figure reference: `sarcoma_rna_classifier/results/external_geo_validation.png`)*

In **`sarcoma_qsp_simulator`**, 2-compartment IV **`DOXORUBICIN`** (`model_auc_total_uM_h = 3.35`, 28-day unbound AUC `1.256253` vs analytical `1.256250 µM·h`, error `0.0002%`) yielded `0.0%` stasis PTA under a plasma-only Hill model, honestly illustrating why intracellular DNA-intercalation kinetics cannot be captured from equilibrium plasma concentration alone. **`TRIFLURIDINE`** with FDA §12.3 accumulation (`2.000× Cmax`, `3.003× AUC₀₋₁₂`) spanned `80.1%` (`fu = 0.04`) to `21.2%` (`fu = 0.01`) Pan-Sarcoma PTA (Ewing `98.4%` vs `42.9%`). Excluding extrapolated `IC50` curves introduced strong upward selection bias (`OLAPARIB` Pan `38.9% → 96.5%`). For the **5-state ferroptosis ODE**, **OOF predictive performance was unestablished** (`GPX4_Chronos n = 72`: ODE `ρ = +0.106` vs `FTH1` `+0.203`, Ridge `+0.197`; `RSL3 n = 25`: `+0.383` vs Ridge `+0.229`; `ERASTIN`: `-0.063` vs Ridge `+0.371`), and high-`AIFM2` `GPX4i+FSP1i` rescue fell steeply with `η_fsp1` (`0.88 → 98.8%`, `0.75 → 88.9%`, `0.60 → 59.3%`, `0.40 → 33.3%`, `0.00 → 0.0%`).

---

## 4. Discussion

By integrating multi-omics discovery with falsification-first QC, normal-tissue profiling, single-cell dissection, zero-shot external validation, and calibrated QSP boundaries, three actionable conclusions emerge:

1. **TME admixture directly explains patient-to-cell-line domain shift**: Removing TME cells in `GSE131309` Smart-seq2 synovial sarcoma moved `9/9` primary patients significantly closer to DepMap SS cell lines (`p = 0.00391`). This provides direct mechanistic evidence supporting the need for domain-specific OOD recalibration when deploying patient-trained RNA classifiers on cultured lines or microarrays.
2. **Prioritize upstream selenocysteine biology and topology-verified surface targets**: While `GPX4` dependence is reproducible across subtypes and CTRP v2, its `317.31 TPM` peripheral-nerve expression and shared malignant/macrophage scRNA-seq signal motivate comparing **`PSTK`/`SEPSECS`** perturbation against direct `GPX4i` in normal neural/renal/cardiac counterscreens. Likewise, **`ADAM12`** should be evaluated strictly as a **CAF/stroma target**, whereas **`PRAME`** (malignant-intrinsic in SS; literature epitope PubMed `29029482`) warrants live-cell non-permeabilized FACS testing.
3. **Honor negative and underpowered results**: Suppressing invalid TARGET-OS survival fits, flagging `SLFN11` subtype confounding, disclosing `DOXORUBICIN` plasma-only limitations, and reporting unestablished ferroptosis OOF performance prevent wasteful downstream experiments. Our companion A4 wet-lab protocol (`docs/wet_lab_validation_protocol_en.md`) translates these findings into three Go/No-Go experiments.

---

## 5. Limitations and Ethics Statement

- **Preclinical/computational scope**: No wet-lab, organoid, animal, or clinical validation has been performed. 2D cultures miss prodrug activation (e.g., ifosfamide) and normal-organ toxicity.
- **Data & sampling limits**: `GSE152048` annotations are marker-inferred; `GSE131309` Smart-seq2 used `CD45` FACS sorting (inflating TME share relative to unsorted 10x); scRNA-seq CAF/endothelial paired contrasts have small sample sizes (`n = 2–4`). `TARGET-OS` covers osteosarcoma only and omits survivor follow-up times.
- **Model limits**: `PRAME`, `CD276`, and `ADAM12` lack experimental extracellular-access verification; `TRIFLURIDINE` remains absent from CTRP/GDSC; ferroptosis ODE OOF performance is unestablished; QSP combination predictions are bliss/loewe reference expectations only.
- **Ethics & privacy**: All datasets are publicly available and de-identified. Zero private patient records or personally identifiable information are included in any repository, script, or output.

---

## 6. Figure Legends

- **Figure 1 (`sarcoma_drug_discovery/results/therapeutic_window_summary.png`)**: Normal-organ therapeutic window (GTEx v10 vital organs and HPA normal-tissue IHC reliability tiers, highlighting `GPX4` `317.31 TPM` peripheral-nerve risk vs `PSTK` `4.78 TPM` and `SEPSECS` `13.09 TPM`) and strict HPA surfaceome screening (`293` `Uncertain` PM entries excluded; `putative_tumor_intrinsic` vs `caf_stroma_enriched` compartment separation).
- **Figure 2 (`sarcoma_drug_discovery/results/scrna_dissection_summary.png`)**: Patient-level pseudo-bulk scRNA-seq dissection across `GSE131309` synovial sarcoma (`Smart-seq2` and `10x`, author-annotated) and `GSE152048` osteosarcoma (`10x`, marker-inferred), resolving `GPX4` (`shared_malignant_and_tme`), `ADAM12` (CAF-enriched across all 3 cohorts), and `PRAME` (malignant-intrinsic SS), alongside paired **TME-stripping** shift (`p_SS 0.020 → 0.518`, DepMap SS distance `0.516 → 0.374`, `p = 0.00391`).
- **Figure 3 (`sarcoma_rna_classifier/results/external_geo_validation.png`)**: Strict zero-shot external validation on independent NCBI GEO patient cohorts (`GSE21122`, `GSE21050`, `GSE17674` Ewing, `GSE108022` RMS), contrasting stateless `zscore` vs `rank` normalization, confusion matrices under linear-to-`log2` scaling shift, patient OOD ROC curves (`Ewing rank AUROC = 0.971`), and raw RNA-seq vs within-GEO recalibrated cosine-distance thresholds.
- **Figure 4 (`sarcoma_qsp_simulator/results/pkpd_pta_reference.png` & `ferroptosis_calibration_and_combos.png`)**: 56-day, 1,000-trial Monte Carlo PTA (`DOXORUBICIN` 2-compartment IV `3.35 µM·h` plasma-only limitation; `TRIFLURIDINE` FDA §12.3 dual-`fu` `80.1%` vs `21.2%`; Bliss/Loewe reference predictions) and 5-state ferroptosis ODE strict 5-fold OOF baseline comparison alongside `eta_fsp1` sensitivity sweep (`0.0% → 98.8%` rescue in `High_AIFM2_Q4`).

---

## 7. Code and Data Availability

- **`sarcoma_drug_discovery` (`v0.2.0`, public, MIT)**: `https://github.com/rizumita/sarcoma_drug_discovery` (`140` tests, `CITATION.cff` / `.zenodo.json` included).
- **`cancer_screen_qc` (`v0.1.1`, public, MIT)**: `https://github.com/rizumita/cancer_screen_qc` (`35/35` tests, `CITATION.cff` / `.zenodo.json` included).
- **Companion packages**: `sarcoma_rna_classifier` (`17/17` tests, MIT) and `sarcoma_qsp_simulator` (`28` tests, MIT) — currently private, reproducible from public APIs and raw consortium releases.
- **Third-party data**: Obtained directly from DepMap, PRISM, ORCESTRA (`CTRPv2.rds`), GDSC, cBioPortal (TCGA-SARC, TARGET-OS), GTEx v10, Human Protein Atlas (CC BY-SA), and NCBI GEO (`GSE21122`, `GSE21050`, `GSE17674`, `GSE108022`, `GSE131309`, `GSE152048`).

---

## References

1. Viswanathan V. S. *et al.* Dependency of a therapy-resistant state of cancer cells on a lipid peroxidase pathway. *Nature* 547, 453–457 (2017).
2. Jerby-Arnon L. *et al.* Opposing immune and genetic mechanisms shape oncogenic programs in synovial sarcoma. *Nat Med* 27, 289–300 (2021). (`GSE131309`)
3. Zhou Y. *et al.* Single-cell RNA landscape of intratumoral heterogeneity and immunosuppressive microenvironment in advanced osteosarcoma. *Nat Commun* 11, 6322 (2020). (`GSE152048`)
4. Barretina J. *et al.* Subtype-specific genomic alterations define new targets for soft-tissue sarcoma therapy. *Nat Genet* 42, 715–721 (2010). (`GSE21122`)
5. Chibon F. *et al.* Validated prediction of clinical outcome in sarcomas and multiple types of cancer on the basis of a gene expression signature related to genome complexity. *Nat Med* 16, 781–787 (2010). (`GSE21050`)
6. Savola S. *et al.* High expression of complement component 5 (C5) at tumor site associates with superior survival in Ewing's sarcoma family of tumours. *ISRN Oncol* (2011). (`GSE17674`)
7. Shern J. F. *et al.* Comprehensive genomic analysis of rhabdomyosarcoma reveals a landscape of alterations affecting a common genetic axis. *Cancer Discov* 4, 216–231 (2014). (`GSE108022`)
8. Chang A. Y. *et al.* Opportunities and challenges for targeting PRAME with a TCR-mimic or membrane-bound epitope antibody. *Clin Cancer Res* (2017). (PubMed `29029482`)
9. Simeoni M. *et al.* Predictive pharmacokinetic-pharmacodynamic modeling of tumor growth kinetics in xenograft models after administration of anticancer agents. *Cancer Res* 64, 1094–1101 (2004).
10. Liston D. R. & Davis M. Clinically relevant concentrations of anticancer drugs: a guide for nonclinical studies. *Clin Cancer Res* 23, 3489–3498 (2017). (`PMC5511563`)
