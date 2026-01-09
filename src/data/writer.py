"""Data writing utilities for BigQuery."""

from datetime import datetime

import pandas as pd
from google.cloud import bigquery
from loguru import logger


def write_to_bigquery(
    df: pd.DataFrame,
    project_id: str,
    dataset_id: str,
    table_id: str,
    if_exists: str = "append",
    client: bigquery.Client | None = None,
) -> None:
    """Write DataFrame to BigQuery table.

    Args:
        df: DataFrame to write
        project_id: GCP project ID
        dataset_id: BigQuery dataset ID
        table_id: BigQuery table ID
        if_exists: What to do if table exists ('fail', 'replace', 'append')
        client: Optional BigQuery client (creates new one if not provided)

    Raises:
        ValueError: If if_exists is not a valid option
        Exception: If write operation fails
    """
    valid_options = {"fail", "replace", "append"}
    if if_exists not in valid_options:
        raise ValueError(f"if_exists must be one of {valid_options}, got '{if_exists}'")

    if client is None:
        client = bigquery.Client(project=project_id)

    full_table_id = f"{project_id}.{dataset_id}.{table_id}"

    # Convert timestamps to strings for JSON serialization
    df_copy = df.copy()
    for col in df_copy.select_dtypes(include=["datetime64"]).columns:
        df_copy[col] = df_copy[col].astype(str)

    rows_to_insert = df_copy.to_dict(orient="records")

    try:
        errors = client.insert_rows_json(full_table_id, rows_to_insert)
        if errors:
            logger.error(f"Errors inserting rows: {errors}")
            raise Exception(f"BigQuery insert errors: {errors}")
        logger.info(f"Inserted {len(rows_to_insert)} rows to {full_table_id}")
    except Exception as e:
        logger.error(f"Failed to write to BigQuery: {e}")
        raise
