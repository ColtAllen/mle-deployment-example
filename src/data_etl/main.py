"""Entry point for data ETL Cloud Run Job."""

import sys

import pandas as pd
from loguru import logger

from src.common.cli_utils import apply_settings_overrides
from src.common.config import Settings, load_config
from src.data_etl.bigquery import BigQueryClient, generate_data
from src.data_etl.cli_etl import parse_args

__all__ = ["main"]


def main(*, settings: Settings | None = None) -> int:
    """Main entry point for data ETL pipeline.

    Args:
        settings: Optional Settings instance (loads from config if None)

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    if settings is None:
        args = parse_args()
        settings = load_config(args.config)
        settings = apply_settings_overrides(settings, args)

    logger.info(f"Starting data ETL pipeline (env={settings.env})")

    bq = BigQueryClient(
        project_id=settings.gcp.project_id,
        dataset_id=settings.gcp.dataset_id,
    )

    # Check if target table has data
    row_count = bq.get_row_count(table_id=settings.gcp.feature_table_id)

    if row_count > 0:
        # Generate synthetic data based on original
        logger.info(f"Table has {row_count} rows, generating synthetic samples...")
        df = generate_data(
            source_path=settings.data_etl.source_path,
            n_samples=settings.data_etl.n_samples,
            categorical_features=settings.training.categorical_features,
            gcs_bucket=settings.data_etl.gcs_bucket,
            seed=settings.data_etl.seed,
        )
    else:
        # Load original data
        logger.info("Table empty, loading original data...")
        df = pd.read_csv(settings.data_etl.source_path)

    # Write to BigQuery (automatically adds ID and LOAD_TIMESTAMP)
    bq.write(
        df=df,
        table_id=settings.gcp.feature_table_id,
    )

    logger.info(f"Wrote {len(df)} rows to BigQuery")
    return 0


if __name__ == "__main__":
    sys.exit(main())
