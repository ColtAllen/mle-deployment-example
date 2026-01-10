"""CLI argument parsing for data ETL pipeline."""

from src.common.cli_utils import parse_args as _parse_args
from src.data_etl.config_etl import DataETLConfig

__all__ = ["parse_args"]


def parse_args():
    """Parse CLI arguments for data ETL pipeline."""
    return _parse_args(
        description="Data ETL pipeline for customer groups",
        struct_types=[DataETLConfig],
        extra_args=[
            ("--project-id", {"type": str, "default": None, "help": "Override GCP project ID"}),
            (
                "--dataset-id",
                {"type": str, "default": None, "help": "Override BigQuery dataset ID"},
            ),
        ],
    )
