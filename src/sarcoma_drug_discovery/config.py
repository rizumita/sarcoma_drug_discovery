"""Pydantic v2 configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class FileSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str | None = None
    url: str | None = None
    required_columns: list[str] = Field(default_factory=list)
    sha256: str | None = None
    matrix_orientation: Literal["auto", "features_x_models", "models_x_features"] = "auto"
    id_column: str = "ModelID"


class DataFilesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: FileSpec = Field(
        default_factory=lambda: FileSpec(
            filename="Model.csv",
            required_columns=[
                "ModelID",
                "OncotreeLineage",
                "OncotreePrimaryDisease",
                "OncotreeSubtype",
            ],
        )
    )
    crispr_effect: FileSpec = Field(
        default_factory=lambda: FileSpec(filename="CRISPRGeneEffect.csv")
    )
    common_essentials: FileSpec = Field(
        default_factory=lambda: FileSpec(filename="CRISPRInferredCommonEssentials.csv")
    )
    prism_matrix: FileSpec = Field(
        default_factory=lambda: FileSpec(
            filename="Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv",
            matrix_orientation="auto",
            id_column="ModelID",
        )
    )
    prism_meta: FileSpec = Field(
        default_factory=lambda: FileSpec(
            filename="Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv",
            required_columns=["broad_id", "name", "moa", "target"],
        )
    )
    prism_secondary: FileSpec = Field(default_factory=FileSpec)
    repurposing_hub_drugs: FileSpec = Field(default_factory=FileSpec)
    repurposing_hub_samples: FileSpec = Field(default_factory=FileSpec)
    omics_expression: FileSpec = Field(default_factory=FileSpec)
    omics_mutations_damaging: FileSpec = Field(default_factory=FileSpec)
    omics_mutations_hotspot: FileSpec = Field(default_factory=FileSpec)
    omics_cn: FileSpec = Field(default_factory=FileSpec)
    omics_fusion: FileSpec = Field(default_factory=FileSpec)
    ctrp_v2: FileSpec = Field(default_factory=FileSpec)
    gdsc2: FileSpec = Field(default_factory=FileSpec)
    gdsc1: FileSpec = Field(default_factory=FileSpec)
    tcga_sarc_tarball: FileSpec = Field(default_factory=FileSpec)
    target_os_tarball: FileSpec = Field(default_factory=FileSpec)
    gtex_median_tpm: FileSpec = Field(default_factory=FileSpec)
    hpa_proteinatlas: FileSpec = Field(default_factory=FileSpec)
    hpa_normal_ihc: FileSpec = Field(default_factory=FileSpec)
    hpa_subcellular: FileSpec = Field(default_factory=FileSpec)
    tcga_surfaceome_tarball: FileSpec = Field(default_factory=FileSpec)
    target_os_surfaceome_tarball: FileSpec = Field(default_factory=FileSpec)


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    depmap_release: str = "DepMap Public 24Q4"
    prism_release: str = "PRISM Repurposing Public 24Q2"
    files: DataFilesConfig = Field(default_factory=DataFilesConfig)


class CohortConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sarcoma_lineages: list[str] = Field(default_factory=lambda: ["Soft Tissue", "Bone"])
    exclude_primary_diseases: list[str] = Field(default_factory=lambda: ["Non-Cancerous"])
    exclude_model_types: list[str] = Field(default_factory=list)
    control_exclude_lineages: list[str] = Field(
        default_factory=lambda: [
            "Soft Tissue",
            "Bone",
            "Myeloid",
            "Lymphoid",
            "Fibroblast",
            "Normal",
            "Other",
        ]
    )
    subtype_split_diseases: list[str] = Field(default_factory=list)
    min_samples_sarcoma: int = Field(default=5, ge=2)
    min_samples_control: int = Field(default=20, ge=2)
    deduplicate_by_patient: bool = False


class CrisprStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sarcoma_mean_max: float = -0.5
    control_mean_min: float = -0.3
    mean_diff_max: float = -0.2
    dependent_score_threshold: float = -0.5
    min_dependent_lines: int = Field(default=2, ge=1)


class PrismStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_diff_max: float = -0.5
    control_median_min: float = -1.5


class SecondaryStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prefer_screen_id: str = "MTS010"
    min_dose_uM: float = Field(default=0.00061, gt=0.0)
    max_dose_uM: float = Field(default=10.0, gt=0.0)
    max_auc_clip: float = Field(default=1.5, gt=0.0)
    min_median_r2: float = Field(default=0.3, ge=-1.0, le=1.0)
    min_auc_diff_max: float = Field(default=-0.1, le=0.0)
    potent_ic50_threshold_uM: float = Field(default=1.0, gt=0.0)
    min_samples_sarcoma: int = Field(default=3, ge=2)
    min_samples_control: int = Field(default=10, ge=2)
    exclude_failed_str_profiling: bool = True


class GeneticBiomarkerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    gene: str
    mode: Literal["mut_or_del", "mut_only", "cn_amp", "cn_del"]
    positive_label: str
    negative_label: str


def _default_genetic_biomarkers() -> list[GeneticBiomarkerSpec]:
    return [
        GeneticBiomarkerSpec(
            name="TP53_altered",
            gene="TP53",
            mode="mut_or_del",
            positive_label="TP53 altered",
            negative_label="TP53 WT",
        ),
        GeneticBiomarkerSpec(
            name="RB1_loss",
            gene="RB1",
            mode="mut_or_del",
            positive_label="RB1 loss",
            negative_label="RB1 intact",
        ),
        GeneticBiomarkerSpec(
            name="CDKN2A_loss",
            gene="CDKN2A",
            mode="mut_or_del",
            positive_label="CDKN2A loss",
            negative_label="CDKN2A intact",
        ),
        GeneticBiomarkerSpec(
            name="ATRX_altered",
            gene="ATRX",
            mode="mut_only",
            positive_label="ATRX altered",
            negative_label="ATRX WT",
        ),
        GeneticBiomarkerSpec(
            name="MDM2_amp",
            gene="MDM2",
            mode="cn_amp",
            positive_label="MDM2 amplified",
            negative_label="MDM2 non-amp",
        ),
        GeneticBiomarkerSpec(
            name="CDK4_amp",
            gene="CDK4",
            mode="cn_amp",
            positive_label="CDK4 amplified",
            negative_label="CDK4 non-amp",
        ),
        GeneticBiomarkerSpec(
            name="MYC_amp",
            gene="MYC",
            mode="cn_amp",
            positive_label="MYC amplified",
            negative_label="MYC non-amp",
        ),
    ]


class BiomarkerStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expressed_tpm_logp1_threshold: float = Field(default=1.0, ge=0.0)
    min_expressed_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    expr_min_samples_sarcoma: int = Field(default=3, ge=2)
    expr_min_samples_control: int = Field(default=10, ge=2)
    cn_amp_threshold: float = Field(default=6.0, gt=2.0)
    cn_del_threshold: float = Field(default=0.5, ge=0.0)
    min_group_size: int = Field(default=4, ge=2)
    min_corr_samples: int = Field(default=10, ge=4)
    binary_mean_diff_abs_min: float = Field(default=0.5, ge=0.0)
    responder_mean_max: float = Field(default=-0.5, le=0.0)
    corr_rho_abs_min: float = Field(default=0.35, ge=0.0, le=1.0)
    corr_high_low_diff_abs_min: float = Field(default=0.5, ge=0.0)
    include_clinical_phases: list[str] = Field(
        default_factory=lambda: ["Approved", "Phase 3", "Phase 2"]
    )
    exclude_pan_toxic: bool = False
    expression_biomarkers: list[str] = Field(
        default_factory=lambda: [
            "SLFN11",
            "MGMT",
            "MDM2",
            "CDK4",
            "BCL2",
            "GPX4",
            "SLC7A11",
            "MYC",
        ]
    )
    genetic_biomarkers: list[GeneticBiomarkerSpec] = Field(
        default_factory=_default_genetic_biomarkers
    )


def _default_proliferation_genes() -> list[str]:
    return [
        "MKI67",
        "TOP2A",
        "PCNA",
        "CDK1",
        "CCNB1",
        "CCNB2",
        "BUB1",
        "AURKA",
        "AURKB",
        "PLK1",
        "BIRC5",
        "MCM2",
        "MCM4",
        "MCM6",
        "TYMS",
        "RRM2",
        "UBE2C",
        "CDC20",
        "NUSAP1",
        "CENPF",
    ]


class ConfounderStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_samples_sarcoma: int = Field(default=5, ge=2)
    min_samples_control: int = Field(default=20, ge=2)
    min_adherent_sarcoma: int = Field(default=3, ge=2)
    robust_p_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    proliferation_genes: list[str] = Field(default_factory=_default_proliferation_genes)


def _default_rms_spotlight_genes() -> list[str]:
    return [
        "PAX3",
        "FOXO1",
        "MYOD1",
        "MYCN",
        "ALK",
        "IGF1R",
        "FGFR4",
        "CDK4",
        "EMC2",
        "MMGT1",
        "ZEB2",
        "TXNRD1",
        "GPX4",
        "SEPHS2",
    ]


class FusionStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_ffpm: float = Field(default=0.0, ge=0.0)
    min_samples_fusion_group: int = Field(default=3, ge=2)
    min_samples_control: int = Field(default=20, ge=2)
    rms_spotlight_genes: list[str] = Field(default_factory=_default_rms_spotlight_genes)


class PathwayStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_pathway_genes: int = Field(default=3, ge=2)
    min_corr_samples: int = Field(default=15, ge=5)
    include_clinical_phases: list[str] = Field(
        default_factory=lambda: ["Approved", "Phase 3", "Phase 2"]
    )


class ExternalValidationStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_samples_sarcoma: int = Field(default=3, ge=2)
    min_samples_control: int = Field(default=10, ge=2)
    gpx4_ferroptosis_compounds: list[str] = Field(
        default_factory=lambda: [
            "1S,3R-RSL-3",
            "RSL3",
            "ML210",
            "ML162",
            "erastin",
            "FIN56",
            "pitavastatin",
            "fluvastatin",
        ]
    )
    repurposing_spotlight_drugs: list[str] = Field(
        default_factory=lambda: [
            "TALAZOPARIB",
            "OLAPARIB",
            "NIRAPARIB",
            "MELPHALAN",
            "METHOTREXATE",
            "TOPOTECAN",
            "TRIFLURIDINE",
            "VORELOXIN",
            "TRILACICLIB",
        ]
    )


class PatientCohortStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_samples_subtype: int = Field(default=5, ge=2)
    min_events_survival: int = Field(default=10, ge=3)
    min_corr_samples: int = Field(default=20, ge=5)
    endpoints: list[str] = Field(default_factory=lambda: ["OS", "PFS"])


class SyntheticLethalityStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_group_size: int = Field(default=4, ge=2)
    min_corr_samples: int = Field(default=10, ge=4)
    focal_prism_drugs: list[str] = Field(
        default_factory=lambda: [
            "DOXORUBICIN",
            "TALAZOPARIB",
            "TRIFLURIDINE",
            "MELPHALAN",
            "TOPOTECAN",
        ]
    )
    focal_ctrp_drugs: list[str] = Field(
        default_factory=lambda: [
            "RSL3",
            "ML210",
            "ERASTIN",
        ]
    )
    focal_gdsc_drugs: list[str] = Field(
        default_factory=lambda: [
            "TALAZOPARIB",
            "OLAPARIB",
            "TOPOTECAN",
            "METHOTREXATE",
        ]
    )
    top_hits_per_pair: int = Field(default=25, ge=1)


class PediatricCohortStatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_events_survival: int = Field(default=10, ge=3)
    min_corr_samples: int = Field(default=15, ge=5)
    endpoints: list[str] = Field(default_factory=lambda: ["OS"])


class TherapeuticWindowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    fetch_missing_cbioportal: bool = False


class ScrnaDissectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    raw_dir: str = "data/raw/scrna"
    gse131309_ss2_annotations: str = "GSM3770931_SyS.tumors_cell.annotations.csv.gz"
    gse131309_ss2_counts: str = "GSM3770931_SyS.tumors_counts.csv.gz"
    gse131309_10x_annotations: str = "GSM3770932_SyS.tumors10x_cell.annotations.csv.gz"
    gse131309_10x_counts: str = "GSM3770932_SyS.tumors10x_counts.csv.gz"
    gse152048_samples: list[str] = Field(
        default_factory=lambda: ["BC2", "BC3", "BC16", "BC21"]
    )
    min_cells_per_group: int = Field(default=5, ge=1)
    min_tme_strip_cells: int = Field(default=10, ge=1)
    os_min_genes_per_cell: int = Field(default=200, ge=1)
    os_min_counts_per_cell: int = Field(default=200, ge=1)
    classifier_panel_yaml: str = "data/raw/scrna/classifier_ref/sarcoma_gene_panel.yaml"
    tcga_sarc_panel_tarball: str = "data/raw/scrna/classifier_ref/sarc_tcga_pan_can_atlas_2018.tar.gz"
    target_os_panel_tarball: str = "data/raw/scrna/classifier_ref/os_target_gdc.tar.gz"
    classifier_c_reg: float = Field(default=0.1, gt=0.0)


class StatisticsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_test: Literal["welch_t"] = "welch_t"
    fdr_method: str = "fdr_bh"
    fdr_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    api_lookup_fdr_threshold: float = Field(default=0.1, gt=0.0, lt=1.0)
    exploratory_p_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    effect_size_method: Literal["welch_cohens_d"] = "welch_cohens_d"
    crispr: CrisprStatsConfig = Field(default_factory=CrisprStatsConfig)
    prism: PrismStatsConfig = Field(default_factory=PrismStatsConfig)
    secondary: SecondaryStatsConfig = Field(default_factory=SecondaryStatsConfig)
    biomarkers: BiomarkerStatsConfig = Field(default_factory=BiomarkerStatsConfig)
    confounders: ConfounderStatsConfig = Field(default_factory=ConfounderStatsConfig)
    fusions: FusionStatsConfig = Field(default_factory=FusionStatsConfig)
    pathways: PathwayStatsConfig = Field(default_factory=PathwayStatsConfig)
    external_validation: ExternalValidationStatsConfig = Field(
        default_factory=ExternalValidationStatsConfig
    )
    patient_cohort: PatientCohortStatsConfig = Field(
        default_factory=PatientCohortStatsConfig
    )
    sl_resistance: SyntheticLethalityStatsConfig = Field(
        default_factory=SyntheticLethalityStatsConfig
    )
    pediatric_cohort: PediatricCohortStatsConfig = Field(
        default_factory=PediatricCohortStatsConfig
    )
    therapeutic_window: TherapeuticWindowConfig = Field(
        default_factory=TherapeuticWindowConfig
    )
    scrna_dissection: ScrnaDissectionConfig = Field(
        default_factory=ScrnaDissectionConfig
    )


class ApprovalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_csv: str | None = "data/reference/pmda_approved.csv"
    enable_chembl_api: bool = True
    enable_kegg_api: bool = False
    api_timeout_seconds: float = Field(default=10.0, gt=0.0)
    api_rate_limit_sleep_seconds: float = Field(default=0.2, ge=0.0)
    cache_path: str = "data/cache/drug_approval_cache.json"
    cache_ttl_days: int = Field(default=30, ge=0)
    non_systemic_keywords: list[str] = Field(
        default_factory=lambda: [
            "topical",
            "ophthalmic",
            "antiseptic",
            "disinfectant",
            "dental",
            "preservative",
            "onychomycosis",
            "diagnostic",
            "imaging",
            "radiopharmaceutical",
            "herpes simplex",
        ]
    )


class PositiveControlsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    known_sarcoma_drugs: list[str] = Field(
        default_factory=lambda: [
            "doxorubicin",
            "pazopanib",
            "trabectedin",
            "eribulin",
            "gemcitabine",
            "docetaxel",
        ]
    )
    known_drivers_by_subtype: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "ewing_sarcoma": ["FLI1", "EWSR1"],
            "rhabdomyosarcoma": ["MYOD1", "PAX3", "FOXO1"],
            "liposarcoma": ["MDM2", "CDK4"],
        }
    )


class PkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_csv: str | None = None
    reachable_ratio_min: float = Field(default=1.0, gt=0.0)
    borderline_ratio_min: float = Field(default=0.25, gt=0.0)


class ReportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_approved_n: int = Field(default=20, ge=1)
    top_targets_n: int = Field(default=20, ge=1)
    top_phase23_n: int = Field(default=10, ge=1)
    heatmap_top_n: int = Field(default=20, ge=1)


class DossierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_candidates: int = Field(default=10, ge=1, le=30)
    include_drugs: list[str] = Field(default_factory=list)
    exclude_non_systemic_pk: bool = True
    include_biomarker_hits: bool = True
    include_secondary_fdr_hits: bool = True


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    random_seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    cohort: CohortConfig = Field(default_factory=CohortConfig)
    statistics: StatisticsConfig = Field(default_factory=StatisticsConfig)
    approval: ApprovalConfig = Field(default_factory=ApprovalConfig)
    positive_controls: PositiveControlsConfig = Field(default_factory=PositiveControlsConfig)
    pk: PkConfig = Field(default_factory=PkConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    dossiers: DossierConfig = Field(default_factory=DossierConfig)


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a YAML mapping: {cfg_path}")
    return PipelineConfig.model_validate(raw)
