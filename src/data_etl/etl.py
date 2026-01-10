"""BigQuery client and data generation utilities."""

import io
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from google.cloud import bigquery, storage
from loguru import logger


class BigQueryClient:
    """BigQuery client for table operations.

    Encapsulates client, project, and dataset for cleaner call sites.
    Implements ID auto-increment and LOAD_TIMESTAMP tracking.
    """

    def __init__(
        self,
        *,
        project_id: str,
        dataset_id: str,
    ) -> None:
        """Initialize BigQuery client.

        Args:
            project_id: GCP project ID
            dataset_id: BigQuery dataset ID
        """
        self._client = bigquery.Client(project=project_id)
        self._project_id = project_id
        self._dataset_id = dataset_id

    @property
    def client(self) -> bigquery.Client:
        """Underlying BigQuery client."""
        return self._client

    @property
    def project_id(self) -> str:
        """GCP project ID."""
        return self._project_id

    @property
    def dataset_id(self) -> str:
        """BigQuery dataset ID."""
        return self._dataset_id

    def get_row_count(self, *, table_id: str) -> int:
        """Get current row count for a table.

        Args:
            table_id: Table name within the dataset

        Returns:
            Row count, or 0 if table doesn't exist or is empty
        """
        try:
            table_ref = bigquery.TableReference(
                bigquery.DatasetReference(self._project_id, self._dataset_id),
                table_id,
            )
            table = self._client.get_table(table_ref)
            return table.num_rows or 0
        except Exception:
            return 0

    def load(self, *, table_id: str) -> pd.DataFrame:
        """Load data from BigQuery table.

        Args:
            table_id: Table name within the dataset

        Returns:
            DataFrame with table contents

        Raises:
            Exception: If load operation fails
        """
        try:
            table_ref = bigquery.TableReference(
                bigquery.DatasetReference(self._project_id, self._dataset_id),
                table_id,
            )
            df: pd.DataFrame = self._client.list_rows(table_ref).to_dataframe()
            logger.info(f"Loaded {len(df)} rows from {table_id}")
            return df
        except Exception as e:
            logger.error(f"Error loading from BigQuery: {e}")
            raise

    def write(
        self,
        *,
        df: pd.DataFrame,
        table_id: str,
        if_exists: str = "append",
    ) -> None:
        """Write DataFrame to BigQuery table.

        Automatically adds:
        - ID column (auto-incremented from current row count)
        - LOAD_TIMESTAMP column (current UTC timestamp)

        Args:
            df: DataFrame to write
            table_id: Target table name
            if_exists: 'fail', 'replace', or 'append'

        Raises:
            ValueError: If if_exists is not valid
            RuntimeError: If insert fails
        """
        valid_options = {"fail", "replace", "append"}
        if if_exists not in valid_options:
            raise ValueError(f"if_exists must be one of {valid_options}")

        # Get current row count for ID offset
        current_count = self.get_row_count(table_id=table_id)

        # Add metadata columns
        df_copy = df.copy()
        df_copy["ID"] = range(current_count + 1, current_count + 1 + len(df))
        df_copy["LOAD_TIMESTAMP"] = datetime.now(UTC).isoformat()

        # Convert timestamps for JSON serialization
        for col in df_copy.select_dtypes(include=["datetime64"]).columns:
            df_copy[col] = df_copy[col].astype(str)

        full_table_id = f"{self._project_id}.{self._dataset_id}.{table_id}"
        rows: list[dict[str, object]] = df_copy.to_dict(orient="records")  # type: ignore[assignment]

        try:
            errors = self._client.insert_rows_json(full_table_id, rows)
            if errors:
                raise RuntimeError(f"BigQuery insert errors: {errors}")
            logger.info(f"Inserted {len(rows)} rows to {full_table_id}")
        except Exception as e:
            logger.error(f"Failed to write to BigQuery: {e}")
            raise


# Keep standalone functions for backwards compatibility during transition
def load_from_bigquery(
    *,
    project_id: str,
    dataset_id: str,
    table_id: str,
) -> pd.DataFrame:
    """Load data from BigQuery table.

    Convenience function that creates a temporary client.
    For multiple operations, use BigQueryClient directly.

    Args:
        project_id: GCP project ID
        dataset_id: BigQuery dataset ID
        table_id: BigQuery table ID

    Returns:
        DataFrame with table contents
    """
    client = BigQueryClient(project_id=project_id, dataset_id=dataset_id)
    return client.load(table_id=table_id)


def write_to_bigquery(
    *,
    df: pd.DataFrame,
    project_id: str,
    dataset_id: str,
    table_id: str,
    if_exists: str = "append",
) -> None:
    """Write DataFrame to BigQuery table.

    Convenience function that creates a temporary client.
    For multiple operations, use BigQueryClient directly.

    Args:
        df: DataFrame to write
        project_id: GCP project ID
        dataset_id: BigQuery dataset ID
        table_id: BigQuery table ID
        if_exists: What to do if table exists ('fail', 'replace', 'append')
    """
    client = BigQueryClient(project_id=project_id, dataset_id=dataset_id)
    client.write(df=df, table_id=table_id, if_exists=if_exists)


def generate_data(
    *,
    source_path: str,
    n_samples: int,
    categorical_features: list[str],
    gcs_bucket: str | None = None,
    seed: int | None = None,
    drift_probability: float = 0.3,
) -> pd.DataFrame:
    """Generate synthetic data by bootstrap sampling.

    Each column is sampled independently with replacement, preserving
    marginal distributions while creating new feature combinations.

    Args:
        source_path: Local path or GCS blob path to source CSV
        n_samples: Number of rows to generate
        categorical_features: List of categorical column names (for drift)
        gcs_bucket: GCS bucket name if source_path is a GCS blob path
        seed: Random seed (None for random)
        drift_probability: Chance of applying drift (default 0.3)

    Returns:
        DataFrame with sampled data
    """
    # Load from GCS or local
    if gcs_bucket:
        original = _load_from_gcs(bucket=gcs_bucket, blob_path=source_path)
    else:
        original = pd.read_csv(source_path)

    rng = np.random.default_rng(seed)

    if rng.random() < drift_probability:
        return _drift_data(
            df=original,
            rng=rng,
            categorical_features=categorical_features,
        )
    else:
        return original.sample(n=n_samples, random_state=seed)


def _load_from_gcs(*, bucket: str, blob_path: str) -> pd.DataFrame:
    """Load CSV from GCS bucket.

    Args:
        bucket: GCS bucket name
        blob_path: Path to blob within bucket

    Returns:
        DataFrame with CSV contents
    """
    client = storage.Client()
    bucket_obj = client.bucket(bucket)
    blob = bucket_obj.blob(blob_path)
    content = blob.download_as_bytes()
    return pd.read_csv(io.BytesIO(content))


def _drift_data(
    *,
    df: pd.DataFrame,
    rng: np.random.Generator,
    categorical_features: list[str],
) -> pd.DataFrame:
    """Introduce data drift to simulate production distribution shift.

    Args:
        df: Source DataFrame
        rng: Random generator
        categorical_features: Categorical column names (for targeted drift)

    Returns:
        DataFrame with drift effects applied
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in categorical_features if c in df.columns]

    effects = rng.choice(
        ["nulls", "out_of_range", "mean_shift", "variance"],
        size=rng.integers(1, 4),
        replace=False,
    )

    match effects:
        case "nulls":
            null_rate = rng.uniform(0.05, 0.15)
            df = df.mask(rng.random(df.shape) < null_rate)
        case "out_of_range":
            for col in rng.choice(numeric_cols, size=min(3, len(numeric_cols)), replace=False):
                df.loc[rng.random(len(df)) < 0.15, col] *= rng.choice([-10, 10])
            if categorical_cols:
                cat_col = rng.choice(categorical_cols)
                df.loc[rng.random(len(df)) < 0.10, cat_col] = rng.choice([-1, 99])
        case "mean_shift":
            for col in rng.choice(numeric_cols, size=min(5, len(numeric_cols)), replace=False):
                df[col] += df[col].std() * rng.uniform(2, 4) * rng.choice([-1, 1])
        case "variance":
            col = rng.choice(numeric_cols)
            df[col] *= rng.uniform(2, 5)

    return df
