"""Entry point for data ETL Cloud Run Job."""

import sys
from datetime import UTC, datetime

from loguru import logger

from src.common.cli_utils import apply_settings_overrides
from src.common.config import load_config
from src.data_etl import BigQueryClient, generate_data, load_from_gcs
from src.data_etl.cli_etl import parse_args

__all__ = ["main"]


def main() -> int:
    """Entry point for data ETL pipeline.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_args()
    settings = load_config(args.config)
    settings = apply_settings_overrides(settings, args)

    run_time = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    logger.info(f"Starting data ETL pipeline on {run_time}")

    bq = BigQueryClient(
        project_id=settings.gcp.project_id,
        dataset_id=settings.gcp.dataset_id,
    )

    # Check if raw table has data
    row_count = bq.get_row_count(table_id=settings.data_etl.raw_table_id)

    if row_count > 0:
        # Generate synthetic data based on original
        logger.info(f"Raw data table has {row_count} rows, generating synthetic samples...")
        new_data = generate_data(
            source_path=settings.data_etl.source_path,
            n_samples=settings.data_etl.n_samples,
            gcs_bucket=settings.data_etl.gcs_bucket,
            seed=settings.data_etl.seed,
            drift_probability=settings.data_etl.drift_probability,
        )
    else:
        # Load original data
        logger.info("Raw table empty, loading original data from GCS...")
        new_data = load_from_gcs(
            bucket=settings.data_etl.gcs_bucket,
            blob_path=settings.data_etl.source_path,
        )

    # Write to BigQuery (automatically adds ID and LOAD_TIMESTAMP)
    bq.write(
        df=new_data,
        table_id=settings.data_etl.raw_table_id,
        if_exists=settings.data_etl.if_exists,
    )

    logger.info(f"Wrote {len(new_data)} rows to BigQuery")
    return 0


if __name__ == "__main__":
    sys.exit(main())
