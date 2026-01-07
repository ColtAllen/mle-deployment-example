"""Pytest configuration and shared fixtures for tests.

This module provides fixtures for:
- Sample data loading
- Mock GCP clients
- Test configuration
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.common.constants import (
    CATEGORICAL_FEATURES,
    PRE_CAMPAIGN_FEATURES,
    TARGET_CLASSES,
)
from src.common.schemas import PredictionRequest
from src.config import Settings


# Paths
FIXTURES_DIR = Path(__file__).parent / "fixtures"
DATA_DIR = Path(__file__).parent.parent / "data"


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    """Get test settings with local environment configuration."""
    return Settings(
        env="local",
        debug=True,
        gcp_project="test-project",
        gcp_region="europe-west3",
        log_level="DEBUG",
    )


@pytest.fixture(scope="session")
def sample_features_df() -> pd.DataFrame:
    """Load sample features dataframe from fixtures.

    Returns 100 rows of real data for unit testing.
    """
    fixture_path = FIXTURES_DIR / "sample_100.csv"
    if fixture_path.exists():
        return pd.read_csv(fixture_path, index_col="comparison_id")

    # Fallback: load from processed data and sample
    features_path = DATA_DIR / "processed" / "pre_campaign_features.csv"
    if features_path.exists():
        df = pd.read_csv(features_path, index_col="comparison_id")
        return df.sample(n=min(100, len(df)), random_state=42)

    # If no data available, create synthetic sample
    pytest.skip("No sample data available")


@pytest.fixture(scope="session")
def sample_targets_df() -> pd.DataFrame:
    """Load sample targets dataframe from fixtures."""
    fixture_path = FIXTURES_DIR / "sample_targets_100.csv"
    if fixture_path.exists():
        return pd.read_csv(fixture_path, index_col="comparison_id")

    # Fallback: load from processed data
    targets_path = DATA_DIR / "processed" / "post_campaign_targets.csv"
    if targets_path.exists():
        df = pd.read_csv(targets_path, index_col="comparison_id")
        return df.sample(n=min(100, len(df)), random_state=42)

    pytest.skip("No sample targets available")


@pytest.fixture
def sample_prediction_request(sample_features_df: pd.DataFrame) -> PredictionRequest:
    """Create a sample prediction request from test data."""
    row = sample_features_df.iloc[0]
    return PredictionRequest(**{feat: float(row[feat]) for feat in PRE_CAMPAIGN_FEATURES})


@pytest.fixture
def sample_feature_dict(sample_features_df: pd.DataFrame) -> dict[str, float]:
    """Get a single row of features as a dictionary."""
    row = sample_features_df.iloc[0]
    return {feat: float(row[feat]) for feat in PRE_CAMPAIGN_FEATURES}


@pytest.fixture
def sample_feature_list(sample_feature_dict: dict[str, float]) -> list[float]:
    """Get a single row of features as a list in standard order."""
    return [sample_feature_dict[feat] for feat in PRE_CAMPAIGN_FEATURES]


@pytest.fixture
def mock_gcs_client() -> MagicMock:
    """Create a mock GCS client for testing."""
    mock_client = MagicMock()
    mock_bucket = MagicMock()
    mock_blob = MagicMock()

    mock_client.bucket.return_value = mock_bucket
    mock_bucket.blob.return_value = mock_blob
    mock_blob.exists.return_value = True

    return mock_client


@pytest.fixture
def mock_bigquery_client() -> MagicMock:
    """Create a mock BigQuery client for testing."""
    mock_client = MagicMock()
    mock_query_job = MagicMock()

    mock_client.query.return_value = mock_query_job
    mock_query_job.result.return_value = []

    return mock_client


@pytest.fixture
def mock_catboost_model() -> MagicMock:
    """Create a mock CatBoost model for testing."""
    import numpy as np

    mock_model = MagicMock()

    # Mock predict method to return class predictions
    mock_model.predict.return_value = np.array([[1]])

    # Mock predict with probability
    mock_model.predict_proba.return_value = np.array([[0.1, 0.7, 0.2]])

    # Mock feature importance
    mock_model.get_feature_importance.return_value = np.random.rand(67)

    return mock_model


@pytest.fixture
def categorical_features() -> list[str]:
    """Get list of categorical feature names."""
    return CATEGORICAL_FEATURES.copy()


@pytest.fixture
def all_features() -> list[str]:
    """Get list of all pre-campaign feature names."""
    return PRE_CAMPAIGN_FEATURES.copy()


@pytest.fixture
def target_classes() -> dict[int, str]:
    """Get target class mapping."""
    return TARGET_CLASSES.copy()


# Async fixtures for FastAPI testing
@pytest.fixture
def anyio_backend() -> str:
    """Configure anyio backend for async tests."""
    return "asyncio"


def pytest_configure(config: Any) -> None:
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line("markers", "unit: marks tests as unit tests")
