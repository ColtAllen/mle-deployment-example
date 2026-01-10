"""CLI argument parsing for data ETL pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import msgspec

from src.common.cli_utils import add_struct_to_parser, merge_cli_overrides
from src.data_etl.config import DataETLConfig


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for data ETL pipeline."""
    parser = argparse.ArgumentParser(
        prog="data-etl",
        description="Data ETL pipeline for customer groups",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml file",
    )

    # Add DataETLConfig fields as CLI overrides
    add_struct_to_parser(parser, DataETLConfig)

    # Add GCP overrides
    parser.add_argument(
        "--project-id",
        type=str,
        default=None,
        help="Override GCP project ID",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=None,
        help="Override BigQuery dataset ID",
    )

    return parser


def parse_args() -> tuple[dict, argparse.Namespace]:
    """Parse CLI arguments and load config.

    Returns:
        Tuple of (merged config dict, parsed args namespace)
    """
    parser = create_parser()
    args = parser.parse_args()

    # Load base config from YAML
    with Path(args.config).open("rb") as f:
        config_dict = msgspec.yaml.decode(f.read())

    # Ensure data_etl section exists
    if "data_etl" not in config_dict:
        config_dict["data_etl"] = {}

    # Merge CLI overrides into data_etl section
    config_dict["data_etl"] = merge_cli_overrides(
        config_dict["data_etl"],
        args,
        DataETLConfig,
    )

    # Handle GCP overrides
    if args.project_id is not None:
        config_dict.setdefault("gcp", {})["project_id"] = args.project_id
    if args.dataset_id is not None:
        config_dict.setdefault("gcp", {})["dataset_id"] = args.dataset_id

    return config_dict, args
