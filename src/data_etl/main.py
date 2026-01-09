"""Entry point for data ETL Cloud Run Job."""

import sys

import msgspec
import pandas as pd
from google.cloud import bigquery
from loguru import logger

from src.config import Settings
from src.data_etl.bigquery import (
    generate_data,
    load_from_bigquery,
    write_to_bigquery,
)
from src.data_etl.cli import parse_args


def main() -> int:
    """Main entry point for data ETL pipeline.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    config_dict, _args = parse_args()

    # Coerce to Settings using msgspec
    settings = msgspec.convert(config_dict, Settings)

    logger.info(f"Starting data ETL pipeline (env={settings.env})")

    client = bigquery.Client(project=settings.gcp.project_id)

    # Check if target table has data
    has_data = False
    try:
        existing_data = load_from_bigquery(
            project_id=settings.gcp.project_id,
            dataset_id=settings.gcp.dataset_id,
            table_id=settings.gcp.feature_table_id,
            client=client,
        )
        has_data = len(existing_data) > 0
    except Exception as e:
        logger.warning(f"Could not load existing data: {e}")
        has_data = False

    if has_data:
        # Generate synthetic data based on original
        logger.info("Table has data, generating synthetic samples...")
        df = generate_data(
            source_path=settings.data_etl.source_path,
            n_samples=settings.data_etl.n_samples,
            seed=settings.data_etl.seed,
        )
    else:
        # Load original data
        logger.info("Table empty, loading original data...")
        df = pd.read_csv(settings.data_etl.source_path)

    # Write to BigQuery
    write_to_bigquery(
        df=df,
        project_id=settings.gcp.project_id,
        dataset_id=settings.gcp.dataset_id,
        table_id=settings.gcp.feature_table_id,
        if_exists="append",
        client=client,
    )

    logger.info(f"Wrote {len(df)} rows to BigQuery")
    return 0


if __name__ == "__main__":
    sys.exit(main())
