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
            ("--project-id", {"type": str, "default": None, "help": "Override GCP project ID"}),
            (
                "--dataset-id",
                {"type": str, "default": None, "help": "Override BigQuery dataset ID"},
            ),
        ],
    )
