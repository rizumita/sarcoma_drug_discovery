# Sarcoma Exploratory Research — Priority Wet-Lab Validation Protocol (A4 1–2 Page Brief)

> **Research Use Only (Non-Clinical)**: This document outlines minimal, hypothesis-testing preclinical experiments derived from public-data computational analyses (`sarcoma_drug_discovery` `v0.2.0`). It does **not** establish clinical efficacy, safety, or dosing, and must **not** be used for medical decisions.

## Objective

To rapidly convert the top 3 computational hypotheses into decisive **Go / No-Go** wet-lab readouts with minimal experimental overhead.

---

## Experiment 1: Independent Non-PRISM Ewing `TRIFLURIDINE` Free-Concentration IC50 & Normal Counterscreen

### Computational Evidence & Gaps
- Strong PRISM Primary signal in Ewing sarcoma (`n=12`, `diff=-1.377`, `FDR=1.63e-4`, HC3 `p=2.39e-7`), yet **5/5** PRISM Secondary Ewing lines overlap Primary and miss Secondary validation thresholds (`Welch p=0.0213`, `BH-FDR=0.188`).
- **Absent from CTRP v2, GDSC1, and GDSC2** — zero independent cell-line dose-response replication to date.
- Clinical exposure requires **tipiracil co-formulation (Lonsurf)**. Due to FDA §12.3 accumulation (`Cmax ~2×`, `AUC₀₋₁₂ ~3×`) and protein-binding lower bound (`>96%` → **`fu <= 0.04`** upper bound), modeled 28-day stasis PTA spans **`80.1%` (`fu=0.04`) vs `21.2%` (`fu=0.01`)**.
- Pan-sarcoma `SLFN11` correlation is likely subtype-confounded (within Ewing `ρ=-0.109, p=0.750`; subtype-adjusted `p=0.597`).

### Suggested Design
- **Cell panel**: **≥ 6 independent Ewing sarcoma lines** absent from PRISM 24Q2 (excluding same-patient siblings such as `RH-41`/`Rh4`; balanced across `SLFN11`-high/low if available) plus GDSC2-replicated positive controls (**`TALAZOPARIB`**, **`TOPOTECAN`**).
- **Normal counterscreen**: Primary human fibroblasts plus hematopoietic progenitors (CD34+ / CFU-GM DLT proxy).
- **Exposure**: 10-point dilution (`0.001–10 µM`) with **measured media free fraction (`fu`)** at 72 h and 120 h (delayed antimetabolite effect), comparing `± tipiracil`.
- **Readouts**: CellTiter-Glo (ATP) + Caspase-3/7 or live-cell imaging for **IC50, Emax, AUC**, and selectivity index **`SI = IC50_normal / IC50_Ewing`**.

### Suggested Go / No-Go Criteria
- **Go**: Free `IC50 <= 0.16 µM` (conservative Day-12 `Cu,max` at `fu=0.01`) in ≥ 4/6 independent Ewing lines with **`SI >= 3`**.
- **No-Go**: Free `IC50 > 0.65 µM` (exceeds even upper-bound `fu=0.04`) or hematopoietic `SI < 1.5`.

---

## Experiment 2: Ferroptosis Therapeutic Window (`PSTK`/`SEPSECS` vs `GPX4`) & `GPX4i × FSP1i` 6×6 Matrix

### Computational Evidence & Gaps
- `GPX4*` / selenocysteine axis persists after Ewing exclusion (`n=56`; `GPX4 HC3 p=0.005`, `PSTK p=1.25e-4`, `FXN p=3.98e-5`) and replicates in independent **CTRP v2** (`RSL3`, `ML210`, `ML162`, `ERASTIN`).
- **GTEx v10 vital-organ risk**: **`GPX4`** is `High_Vital_Organ_Risk` (**`317.31 TPM`** in `Nerve_Tibial`), whereas **`PSTK`** (**`4.78 TPM`**) and **`SEPSECS`** (**`13.09 TPM`**, IHC missing) are `Moderate_Caution`.
- **scRNA-seq (`GSE131309`/`GSE152048`)**: `GPX4` is **`shared_malignant_and_tme`** (SS2 Mal `1.28` vs Mac `1.25`, `p=0.820`), raising macrophage/TME toxicity questions.
- **QSP caveat**: The 5-state ferroptosis ODE has **unestablished OOF predictive performance**, and high-`AIFM2` rescue varies steeply with `η_fsp1` (`0.88→98.8%`, `0.40→33.3%`, `0.00→0%`). Experimental synergy measurement is mandatory.

### Suggested Design
- **Cell panel**: `GPX4`-sensitive lines (Ewing/UPS, ≥ 2 each) vs `GPX4`-resistant/high-`AIFM2` lines (**RMS**, ≥ 2) plus normal controls (fibroblasts, **iPSC-cardiomyocytes / renal proximal tubule epithelial cells**, sensory neurons if accessible).
- **Combination matrix**: **6×6 checkerboard** of **`GPX4i` (`RSL3`/`ML210`) × `FSP1i` (`iFSP1`)**, with mandatory **Ferrostatin-1 / Liproxstatin-1 rescue arms** to confirm ferroptosis-specific killing.
- **Pathway comparison**: Direct `GPX4i` vs **`PSTK`/`SEPSECS` KO/siRNA** comparing cancer-vs-normal `SI`, lipid peroxidation (BODIPY-C11), and GPX4 protein depletion.

### Suggested Go / No-Go Criteria
- **Go**: **≥ 80% rescue** by Ferrostatin-1; **Bliss excess >= 0.20** with confirmed synergy in high-`AIFM2`/RMS lines; improved normal-cell **`SI`** for `PSTK`/`SEPSECS` perturbation over direct `GPX4i`.
- **No-Go**: Normal renal/neural/cardiac **`SI < 2`**, or cell death refractory to Ferrostatin-1.

---

## Experiment 3: Live-Cell Surface Topology & Internalization FACS (`PRAME`, `CD276`, `ADAM12`)

### Computational Evidence & Gaps
- Pillar 1 primary computational screen yields `adc_primary_screen_pass=20` (`patient_unmeasured=3`, `ihc_unmeasured=11`), `cart_primary_screen_pass=1` (`ADAM12`), **`cart_tumor_intrinsic_screen_pass=0`**, and **`extracellular_access_verified=0`**.
- scRNA-seq orthogonally confirms **`ADAM12` is CAF-enriched across all 3 cohorts** (not a direct tumor-cell target), **`PRAME` is the cleanest malignant-intrinsic target** (SS2 Mal `1.58` vs Mac `0.15`, `FDR=0.025`; literature extracellular epitope report PubMed `29029482`, though canonical membrane prediction is negative), and **`CD276` is broad** (malignant + CAF + endothelial + macrophage).

### Suggested Design
- **Cell panel**: Synovial sarcoma (`PRAME`-high), OS/UPS lines, and **primary human CAFs / normal fibroblasts**.
- **Topology check**: **Non-permeabilized (live-cell) vs permeabilized flow cytometry** with isotype controls to separate accessible extracellular epitopes from intracellular signal (`PRAME`: membrane-bound antibody vs pHLA dependence; `ADAM12`: malignant vs CAF protein density; `CD276` benchmark; optional `FZD10`/`CD70`/`NECTIN3`).
- **ADC internalization**: pHrodo-labeled antibody assay at 0, 2, 6, and 24 h to assess lysosomal trafficking.

### Suggested Go / No-Go Criteria
- **Go**: Non-permeabilized live-cell binding **MFI fold ≥ 3** over isotype and **≥ 5×** over normal fibroblasts/epithelia (plus significant 24 h internalization for ADC candidates).
- **No-Go**: Permeabilization-only staining (no extracellular access), or comparable expression on vital normal cells.

---

## Reference Repositories
- Analysis pipeline: `https://github.com/rizumita/sarcoma_drug_discovery` (`v0.2.0`)
- QC audit CLI: `https://github.com/rizumita/cancer_screen_qc` (`v0.1.1`)
- Integrated summaries: [executive_summary_ja.md](executive_summary_ja.md) / [executive_summary_en.md](executive_summary_en.md)
