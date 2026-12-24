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


class ReportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_approved_n: int = Field(default=20, ge=1)
    top_targets_n: int = Field(default=20, ge=1)
    top_phase23_n: int = Field(default=10, ge=1)
    heatmap_top_n: int = Field(default=20, ge=1)


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    random_seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    cohort: CohortConfig = Field(default_factory=CohortConfig)
    statistics: StatisticsConfig = Field(default_factory=StatisticsConfig)
    approval: ApprovalConfig = Field(default_factory=ApprovalConfig)
    positive_controls: PositiveControlsConfig = Field(default_factory=PositiveControlsConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)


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
