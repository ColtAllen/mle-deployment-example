"""CLI argument parsing for data ETL pipeline."""

import argparse

from src.common.cli_utils import parse_args as _parse_args
from src.data_etl.config_etl import DataETLConfig

__all__ = ["parse_args"]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for data ETL pipeline."""
    return _parse_args(
        description="Data ETL pipeline for code challenge",
        struct_types=[DataETLConfig],
        extra_args=[
            ("--project-id", {"type": str, "default": None, "help": "Override GCP project ID"}),
            (
                "--dataset-id",
                {"type": str, "default": None, "help": "Override BigQuery dataset ID"},
            ),
            (
                "--gcs-bucket",
                {"type": str, "default": None, "help": "Override GCS bucket name"},
            ),
        ],
    )
