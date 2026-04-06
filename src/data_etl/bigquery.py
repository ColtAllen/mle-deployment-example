"""BigQuery client for table operations."""

from datetime import UTC, datetime

import pandas as pd
import pandas_gbq
from google.cloud import bigquery
from loguru import logger

__all__ = ["BigQueryClient"]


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
            if_exists: Behavior when table exists ('fail', 'replace', 'append')
        """
        current_count = self.get_row_count(table_id=table_id)

        df_copy = df.copy()
        df_copy["ID"] = range(current_count + 1, current_count + 1 + len(df))
        df_copy["LOAD_TIMESTAMP"] = datetime.now(UTC)

        pandas_gbq.to_gbq(
            df_copy,
            f"{self._dataset_id}.{table_id}",
            project_id=self._project_id,
            if_exists=if_exists,
        )
        logger.info(f"Inserted {len(df_copy)} rows to {table_id}")

    def check_retraining_flag(self, *, table_id: str) -> bool:
        """Check if retraining is needed for the latest batch.

        Queries the metadata table for RETRAIN_FLAG on the most recent batch.
        Returns True if retraining is needed (RETRAIN_FLAG=TRUE, empty table,
        or query error).

        Args:
            table_id: Metadata table containing RETRAIN_FLAG column
                      (from config.yaml, not user input)

        Returns:
            True if RETRAIN_FLAG=TRUE for latest batch or on error,
            False if RETRAIN_FLAG=FALSE
        """
        # table_id comes from trusted config.yaml, not user input
        full_table_id = f"{self._project_id}.{self._dataset_id}.{table_id}"

        query = f"""
            SELECT RETRAIN_FLAG
            FROM `{full_table_id}`
            WHERE LOAD_TIMESTAMP = (
                SELECT MAX(LOAD_TIMESTAMP)
                FROM `{full_table_id}`
            )
            LIMIT 1
        """  # nosec B608 - table_id from trusted config, not user input

        try:
            result = self._client.query(query).result()
            row = next(iter(result), None)
            if row is None:
                logger.warning(f"No data in {table_id}, proceeding with training")
                return True
            flag = bool(row.RETRAIN_FLAG)
            logger.info(f"Retraining flag from {table_id}: {flag}")
            return flag
        except Exception as e:
            logger.error(f"Error checking retraining flag: {e}")
            return True  # Default to training on error
