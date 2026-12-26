"""CLI entry point and end-to-end pipeline orchestrator."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

from sarcoma_drug_discovery.analyze_biomarkers import run_analyze_biomarkers
from sarcoma_drug_discovery.analyze_confounders import run_analyze_confounders
from sarcoma_drug_discovery.analyze_drugs import run_analyze_drugs
from sarcoma_drug_discovery.analyze_external_validation import run_analyze_external_validation
from sarcoma_drug_discovery.analyze_fusions import run_analyze_fusions
from sarcoma_drug_discovery.analyze_pathways import run_analyze_pathways
from sarcoma_drug_discovery.analyze_patient_cohort import run_analyze_patient_cohort
from sarcoma_drug_discovery.analyze_pediatric_cohort import run_analyze_pediatric_cohort
from sarcoma_drug_discovery.analyze_pk import run_analyze_pk
from sarcoma_drug_discovery.analyze_scrna_dissection import run_analyze_scrna_dissection
from sarcoma_drug_discovery.analyze_secondary import run_analyze_secondary
from sarcoma_drug_discovery.analyze_sensitivity import run_analyze_sensitivity
from sarcoma_drug_discovery.analyze_synthetic_lethality import run_analyze_synthetic_lethality
from sarcoma_drug_discovery.analyze_targets import run_analyze_targets
from sarcoma_drug_discovery.analyze_therapeutic_window import run_analyze_therapeutic_window
from sarcoma_drug_discovery.config import PipelineConfig, load_config
from sarcoma_drug_discovery.fetch_data import fetch_all_data
from sarcoma_drug_discovery.generate_dossiers import run_generate_dossiers
from sarcoma_drug_discovery.generate_report import run_generate_report
from sarcoma_drug_discovery.preprocess import run_preprocess

ALL_STEPS = (
    "fetch",
    "preprocess",
    "targets",
    "drugs",
    "secondary",
    "biomarkers",
    "pk",
    "confounders",
    "fusions",
    "pathways",
    "dossiers",
    "sensitivity",
    "external_val",
    "patient_cohort",
    "sl_resistance",
    "pediatric_cohort",
    "therapeutic_window",
    "scrna_dissection",
    "report",
)

logger = logging.getLogger(__name__)


def run_pipeline(
    config: PipelineConfig,
    base_dir: Path,
    *,
    steps: Sequence[str] = ALL_STEPS,
    force_fetch: bool = False,
    session: Any = None,
) -> dict[str, Any]:
    """Execute selected pipeline steps in order."""
    base_dir = Path(base_dir).resolve()
    invalid = [s for s in steps if s not in ALL_STEPS]
    if invalid:
        raise ValueError(f"Unknown pipeline steps: {invalid}. Valid steps: {ALL_STEPS}")

    outputs: dict[str, Any] = {}
    target_audit: dict[str, dict[str, int]] | None = None
    drug_audit: dict[str, dict[str, int]] | None = None

    for step in ALL_STEPS:
        if step not in steps:
            continue
        logger.info("=== Running step: %s ===", step)
        if step == "fetch":
            outputs["fetch"] = fetch_all_data(config, base_dir, force=force_fetch)
        elif step == "preprocess":
            outputs["preprocess"] = run_preprocess(config, base_dir)
        elif step == "targets":
            target_audit = run_analyze_targets(config, base_dir)
            outputs["targets"] = target_audit
        elif step == "drugs":
            drug_audit = run_analyze_drugs(config, base_dir, session=session)
            outputs["drugs"] = drug_audit
        elif step == "secondary":
            outputs["secondary"] = run_analyze_secondary(config, base_dir)
        elif step == "biomarkers":
            outputs["biomarkers"] = run_analyze_biomarkers(config, base_dir)
        elif step == "pk":
            outputs["pk"] = run_analyze_pk(config, base_dir)
        elif step == "confounders":
            outputs["confounders"] = run_analyze_confounders(config, base_dir)
        elif step == "fusions":
            outputs["fusions"] = run_analyze_fusions(config, base_dir)
        elif step == "pathways":
            outputs["pathways"] = run_analyze_pathways(config, base_dir)
        elif step == "dossiers":
            outputs["dossiers"] = run_generate_dossiers(config, base_dir)
        elif step == "sensitivity":
            outputs["sensitivity"] = run_analyze_sensitivity(config, base_dir)
        elif step == "external_val":
            outputs["external_val"] = run_analyze_external_validation(config, base_dir)
        elif step == "patient_cohort":
            outputs["patient_cohort"] = run_analyze_patient_cohort(config, base_dir)
        elif step == "sl_resistance":
            outputs["sl_resistance"] = run_analyze_synthetic_lethality(config, base_dir)
        elif step == "pediatric_cohort":
            outputs["pediatric_cohort"] = run_analyze_pediatric_cohort(config, base_dir)
        elif step == "therapeutic_window":
            if config.statistics.therapeutic_window.enabled:
                outputs["therapeutic_window"] = run_analyze_therapeutic_window(
                    config,
                    base_dir,
                    fetch_missing_cbioportal=config.statistics.therapeutic_window.fetch_missing_cbioportal,
                )
            else:
                outputs["therapeutic_window"] = {"enabled": False, "skipped": True}
        elif step == "scrna_dissection":
            if config.statistics.scrna_dissection.enabled:
                outputs["scrna_dissection"] = run_analyze_scrna_dissection(config, base_dir)
            else:
                outputs["scrna_dissection"] = {"enabled": False, "skipped": True}
        elif step == "report":
            outputs["report"] = run_generate_report(
                config,
                base_dir,
                target_audit=target_audit,
                drug_audit=drug_audit,
            )

    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sarcoma-pipeline",
        description="Sarcoma drug discovery & clinical-priority drug repurposing pipeline (Phase 1 + Phase 2).",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--base-dir",
        default=".",
        help="Project base directory containing data/ and results/ (default: .).",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS,
        default=list(ALL_STEPS),
        help="Pipeline steps to execute in order.",
    )
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Re-download raw data files even if they already exist locally.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config(args.config)
    run_pipeline(
        config,
        Path(args.base_dir),
        steps=args.steps,
        force_fetch=args.force_fetch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
