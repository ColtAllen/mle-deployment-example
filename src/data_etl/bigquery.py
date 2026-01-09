"""Data I/O utilities for BigQuery and CSV operations."""

import numpy as np
import pandas as pd
from google.cloud import bigquery
from loguru import logger


def generate_data(
    source_path: str = "data/raw/customerGroups.csv",
    n_samples: int = 1000,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate synthetic data by bootstrap sampling original dataset.

    Each column is sampled independently with replacement, preserving
    marginal distributions while creating new feature combinations.

    Args:
        source_path: Path to original CSV
        n_samples: Number of rows to generate
        seed: Random seed for reproducibility

    Returns:
        DataFrame with sampled data, with drift applied ~30% of the time
    """
    rng = np.random.default_rng(seed)
    original = pd.read_csv(source_path)

    data = {
        col: rng.choice(original[col].to_numpy(), size=n_samples, replace=True)
        for col in original.columns
    }
    df = pd.DataFrame(data)

    if rng.binomial(1, 0.3):
        df = _drift_data(df, rng)

    return df


def _drift_data(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Introduce data drift to simulate production distribution shift."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in ["c_5", "c_6", "c_7", "c_8", "c_24"] if c in df.columns]

    effects = rng.choice(
        ["nulls", "out_of_range", "mean_shift", "variance"],
        size=rng.integers(1, 4),
        replace=False,
    )

    for effect in effects:
        if effect == "nulls":
            null_rate = rng.uniform(0.05, 0.15)
            df = df.mask(rng.random(df.shape) < null_rate)

        elif effect == "out_of_range":
            for col in rng.choice(numeric_cols, size=min(3, len(numeric_cols)), replace=False):
                df.loc[rng.random(len(df)) < 0.15, col] *= rng.choice([-10, 10])
            if categorical_cols:
                cat_col = rng.choice(categorical_cols)
                df.loc[rng.random(len(df)) < 0.10, cat_col] = rng.choice([-1, 99])

        elif effect == "mean_shift":
            for col in rng.choice(numeric_cols, size=min(5, len(numeric_cols)), replace=False):
                df[col] += df[col].std() * rng.uniform(2, 4) * rng.choice([-1, 1])

        elif effect == "variance":
            col = rng.choice(numeric_cols)
            df[col] *= rng.uniform(2, 5)

    return df


def load_from_csv(
    features_path: str,
    targets_path: str,
    target_column: str = "target",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load features and targets from CSV files.

    Args:
        features_path: Path to features CSV
        targets_path: Path to targets CSV
        target_column: Name of target column

    Returns:
        Tuple of (features DataFrame, target Series)
    """
    features = pd.read_csv(features_path)
    targets = pd.read_csv(targets_path)[target_column].copy()

    logger.info(f"Loaded {len(features)} rows from CSV")
    return features, targets


def load_from_bigquery(
    project_id: str,
    dataset_id: str,
    table_id: str,
    client: bigquery.Client | None = None,
) -> pd.DataFrame:
    """Load data from BigQuery table.

    Args:
        project_id: GCP project ID
        dataset_id: BigQuery dataset ID
        table_id: BigQuery table ID
        client: Optional BigQuery client (creates new one if not provided)

    Returns:
        DataFrame with table contents
    """
    if client is None:
        client = bigquery.Client(project=project_id)

    try:
        table_ref = bigquery.TableReference(
            bigquery.DatasetReference(project_id, dataset_id),
            table_id,
        )
        df: pd.DataFrame = client.list_rows(table_ref).to_dataframe()
        logger.info(f"Loaded {len(df)} rows from BigQuery table {table_id}")
        return df
    except Exception as e:
        logger.error(f"Error loading data from BigQuery: {e}")
        raise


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
