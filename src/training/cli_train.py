"""CLI argument parsing for training pipeline."""

import argparse

from src.common.cli_utils import parse_args as _parse_args
from src.training.config_train import TrainingConfig

__all__ = ["parse_args"]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training pipeline."""
    return _parse_args(
        description="Train customer profitability prediction model",
        struct_types=[TrainingConfig],
        extra_args=[
            (
                "--use-local-data",
                {"action": "store_true", "help": "Use local CSV files instead of BigQuery"},
            ),
            (
                "--use-dbt",
                {"action": "store_true", "help": "Use dbt-processed data from data/processed/"},
            ),
            (
                "--local-data-path",
                {"type": str, "default": None, "help": "Path to local CSV data file"},
            ),
            (
                "--experiment-name",
                {"type": str, "default": None, "help": "Override Vertex AI experiment name"},
            ),
            ("--skip-drift-check", {"action": "store_true", "help": "Skip data drift detection"}),
            ("--project-id", {"type": str, "default": None, "help": "Override GCP project ID"}),
            (
                "--dataset-id",
                {"type": str, "default": None, "help": "Override BigQuery dataset ID"},
            ),
            (
                "--iterations",
                {"type": str, "default": None, "help": "Override CatBoost iterations"},
            ),
            (
                "--learning-rate",
                {"type": str, "default": None, "help": "Override CatBoost learning rate"},
            ),
            ("--depth", {"type": str, "default": None, "help": "Override CatBoost tree depth"}),
        ],
    )
