"""CLI argument parsing for training pipeline."""

from __future__ import annotations

import argparse

from src.common.cli_utils import add_struct_to_parser
from src.common.config import Settings, load_config
from src.training.config import TrainingConfig


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for training pipeline."""
    parser = argparse.ArgumentParser(description="Train customer profitability prediction model")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml file (default: config.yaml)",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Model version (default: timestamp-based)",
    )
    parser.add_argument(
        "--use-local-data",
        action="store_true",
        help="Use local CSV files instead of BigQuery",
    )
    parser.add_argument(
        "--use-dbt",
        action="store_true",
        help="Use dbt-processed data from data/processed/",
    )
    parser.add_argument(
        "--local-data-path",
        type=str,
        default=None,
        help="Path to local CSV data file",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Override Vertex AI experiment name",
    )
    parser.add_argument(
        "--skip-drift-check",
        action="store_true",
        help="Skip data drift detection",
    )

    # Add TrainingConfig fields as CLI overrides
    add_struct_to_parser(parser, TrainingConfig)

    # Add commonly overridden CatBoost params
    parser.add_argument(
        "--iterations",
        type=str,
        default=None,
        help="Override CatBoost iterations",
    )
    parser.add_argument(
        "--learning-rate",
        type=str,
        default=None,
        help="Override CatBoost learning rate",
    )
    parser.add_argument(
        "--depth",
        type=str,
        default=None,
        help="Override CatBoost tree depth",
    )

    return parser


def parse_args() -> tuple[Settings, argparse.Namespace]:
    """Parse CLI arguments and load config.

    Returns:
        Tuple of (Settings instance, parsed args namespace)
    """
    parser = create_parser()
    args = parser.parse_args()

    # Load settings from config file
    settings = load_config(args.config)

    return settings, args
