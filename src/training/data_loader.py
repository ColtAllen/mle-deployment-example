"""Data loading from BigQuery for model training."""

from typing import Any

import pandas as pd
from google.cloud import bigquery
from loguru import logger
from sklearn.model_selection import train_test_split

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.config import Settings
from src.training.config import TrainingConfig


class DataLoader:
    """Load training data from BigQuery marts."""

    def __init__(
        self,
        config: TrainingConfig | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize data loader."""
        self.config = config or TrainingConfig()
        self.settings = settings or Settings()
        self._client: bigquery.Client | None = None

    @property
    def client(self) -> bigquery.Client:
        """Lazy-initialize BigQuery client."""
        if self._client is None:
            self._client = bigquery.Client(project=self.settings.gcp_project)
        return self._client

    def load_features(self) -> pd.DataFrame:
        """Load features from mart_features table."""
        table = f"{self.settings.bigquery_dataset}.mart_features"
        query = f"""
        SELECT *
        FROM `{self.settings.gcp_project}.{table}`
        """
        logger.info(f"Loading features from {table}")
        df = self.client.query(query).to_dataframe()
        logger.info(f"Loaded {len(df)} feature rows")
        return df

    def load_targets(self) -> pd.DataFrame:
        """Load targets from mart_targets table."""
        table = f"{self.settings.bigquery_dataset}.mart_targets"
        query = f"""
        SELECT comparison_id, target
        FROM `{self.settings.gcp_project}.{table}`
        """
        logger.info(f"Loading targets from {table}")
        df = self.client.query(query).to_dataframe()
        logger.info(f"Loaded {len(df)} target rows")
        return df

    def load_training_data(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Load and split training data.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Load features and targets
        features_df = self.load_features()
        targets_df = self.load_targets()

        # Merge on comparison_id
        df = features_df.merge(targets_df, on="comparison_id", how="inner")
        logger.info(f"Merged dataset: {len(df)} rows")

        # Extract feature matrix and target
        X = df[PRE_CAMPAIGN_FEATURES]
        y = df["target"]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

        logger.info(
            f"Train set: {len(X_train)} rows, Test set: {len(X_test)} rows"
        )
        logger.info(f"Target distribution (train): {y_train.value_counts().to_dict()}")

        return X_train, X_test, y_train, y_test

    def load_from_dataframe(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Load training data from an in-memory DataFrame.

        Useful for testing and local development.

        Args:
            df: DataFrame with features and target column

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X = df[PRE_CAMPAIGN_FEATURES]
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

        return X_train, X_test, y_train, y_test

    def load_reference_data(self) -> pd.DataFrame | None:
        """
        Load reference data for drift detection.

        Returns:
            Reference DataFrame or None if not found
        """
        reference_path = f"gs://{self.config.model_bucket}/reference/training_reference.parquet"

        try:
            df = pd.read_parquet(reference_path)
            logger.info(f"Loaded reference data: {len(df)} rows")
            return df
        except Exception as e:
            logger.warning(f"Could not load reference data: {e}")
            return None

    def save_reference_data(self, df: pd.DataFrame) -> str:
        """
        Save reference data for future drift detection.

        Args:
            df: Training data to save as reference

        Returns:
            GCS path where reference was saved
        """
        reference_path = f"gs://{self.config.model_bucket}/reference/training_reference.parquet"
        df.to_parquet(reference_path, index=False)
        logger.info(f"Saved reference data to {reference_path}")
        return reference_path

    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute arbitrary BigQuery query."""
        return self.client.query(query).to_dataframe()

    def get_data_stats(self) -> dict[str, Any]:
        """Get statistics about available training data."""
        features_count = self.execute_query(
            f"SELECT COUNT(*) as cnt FROM `{self.settings.gcp_project}.{self.settings.bigquery_dataset}.mart_features`"
        )["cnt"].iloc[0]

        targets_count = self.execute_query(
            f"SELECT COUNT(*) as cnt FROM `{self.settings.gcp_project}.{self.settings.bigquery_dataset}.mart_targets`"
        )["cnt"].iloc[0]

        target_dist = self.execute_query(
            f"""
            SELECT target, COUNT(*) as cnt
            FROM `{self.settings.gcp_project}.{self.settings.bigquery_dataset}.mart_targets`
            GROUP BY target
            ORDER BY target
            """
        )

        return {
            "features_count": int(features_count),
            "targets_count": int(targets_count),
            "target_distribution": target_dist.set_index("target")["cnt"].to_dict(),
        }
