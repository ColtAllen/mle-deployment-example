"""Unit tests for training module."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from catboost import Pool

from src.serving.constants import CATEGORICAL_FEATURES, PRE_CAMPAIGN_FEATURES
from src.training.config import CatBoostConfig, TrainingConfig
from src.training.train import (
    fit_model,
    k_fold_cross_validation,
    load_training_data,
    preprocess_training_data,
)


class TestCatBoostConfig:
    """Tests for CatBoostConfig msgspec Struct."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = CatBoostConfig()
        assert config.iterations == 500
        assert config.loss_function == "MultiClass"
        assert config.eval_metric == "Accuracy"
        assert config.random_seed == 42

    def test_to_dict(self) -> None:
        """Test conversion to dict."""
        config = CatBoostConfig(iterations=100, learning_rate=0.1)
        params = config.to_dict()

        assert params["iterations"] == 100
        assert params["learning_rate"] == 0.1
        assert "loss_function" in params

    def test_custom_values(self) -> None:
        """Test creating config with custom values."""
        config = CatBoostConfig(
            iterations=200,
            learning_rate=0.05,
            depth=8,
            early_stopping_rounds=25,
        )
        assert config.iterations == 200
        assert config.learning_rate == 0.05
        assert config.depth == 8
        assert config.early_stopping_rounds == 25


class TestTrainingConfig:
    """Tests for TrainingConfig msgspec Struct."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = TrainingConfig()
        assert config.test_size == 0.20
        assert config.random_state == 38
        assert len(config.categorical_features) == 5
        assert config.cv_folds == 5

    def test_categorical_features_default(self) -> None:
        """Test default categorical features list."""
        config = TrainingConfig()
        expected = ["c_5", "c_6", "c_7", "c_8", "c_24"]
        assert config.categorical_features == expected


class TestLoadTrainingData:
    """Tests for load_training_data function."""

    def test_load_from_csv_mode(self) -> None:
        """Test loading data from CSV files (use_dbt=True)."""
        features_df = pd.DataFrame(
            {
                "feature1": [1.0, 2.0, 3.0],
                "feature2": [4.0, 5.0, 6.0],
            }
        )
        targets_df = pd.DataFrame({"target": [0, 1, 2]})

        with patch("src.training.train.pd.read_csv") as mock_read:
            mock_read.side_effect = [features_df, targets_df]

            mock_client = MagicMock()
            features, target = load_training_data(
                bq_client=mock_client,
                project_id="test",
                dataset_id="raw",
                feature_table_id="test_features",
                target_table_id="test_targets",
                use_dbt=True,
            )

            assert len(features) == 3
            assert len(target) == 3

    def test_load_from_bigquery_mode(self) -> None:
        """Test loading data from BigQuery (use_dbt=False)."""
        mock_client = MagicMock()

        features_df = pd.DataFrame(
            {
                "feature1": [1.0, 2.0, 3.0],
                "feature2": [4.0, 5.0, 6.0],
            }
        )
        targets_df = pd.DataFrame({"target": [0, 1, 2]})

        # Mock list_rows to return different results for each call
        mock_features_iterator = MagicMock()
        mock_features_iterator.to_dataframe.return_value = features_df
        mock_targets_iterator = MagicMock()
        mock_targets_iterator.to_dataframe.return_value = targets_df
        mock_client.list_rows.side_effect = [mock_features_iterator, mock_targets_iterator]

        features, target = load_training_data(
            bq_client=mock_client,
            project_id="test-project",
            dataset_id="raw",
            feature_table_id="pre_campaign_features",
            target_table_id="post_campaign_targets",
            use_dbt=False,
        )

        assert len(features) == 3
        assert len(target) == 3
        assert mock_client.list_rows.call_count == 2


class TestPreprocessTrainingData:
    """Tests for preprocess_training_data function."""

    @pytest.fixture
    def sample_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Generate sample data for preprocessing tests."""
        np.random.seed(42)
        features = pd.DataFrame({col: np.random.randn(100) for col in PRE_CAMPAIGN_FEATURES})
        # Convert categorical columns to int
        for cat_col in CATEGORICAL_FEATURES:
            features[cat_col] = np.random.randint(0, 5, size=100)
        target = pd.Series(np.random.randint(0, 3, size=100), name="target")
        return features, target

    def test_returns_pool(self, sample_data: tuple[pd.DataFrame, pd.Series]) -> None:
        """Test that function returns a CatBoost Pool."""
        features, target = sample_data
        pool = preprocess_training_data(features, target)

        assert isinstance(pool, Pool)

    def test_handles_categorical_features(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test that categorical features are properly handled."""
        features, target = sample_data
        pool = preprocess_training_data(
            features,
            target,
            categorical_features=CATEGORICAL_FEATURES,
        )

        assert isinstance(pool, Pool)

    def test_drops_specified_columns(self, sample_data: tuple[pd.DataFrame, pd.Series]) -> None:
        """Test that specified columns are dropped."""
        features, target = sample_data
        features["ID"] = range(len(features))

        pool = preprocess_training_data(
            features,
            target,
            drop_columns=["ID"],
        )

        assert isinstance(pool, Pool)


class TestKFoldCrossValidation:
    """Tests for k_fold_cross_validation function."""

    @pytest.fixture
    def sample_pool(self) -> Pool:
        """Create a sample Pool for CV testing."""
        np.random.seed(42)
        n_samples = 200
        features = pd.DataFrame({col: np.random.randn(n_samples) for col in PRE_CAMPAIGN_FEATURES})
        for cat_col in CATEGORICAL_FEATURES:
            features[cat_col] = np.random.randint(0, 5, size=n_samples)
        target = pd.Series(np.random.randint(0, 3, size=n_samples))

        cat_indices = [
            i for i, col in enumerate(PRE_CAMPAIGN_FEATURES) if col in CATEGORICAL_FEATURES
        ]
        return Pool(features, target, cat_features=cat_indices)

    def test_returns_scores_and_iterations(self, sample_pool: Pool) -> None:
        """Test CV returns scores DataFrame and iteration count."""
        model_config = {
            "iterations": 10,
            "loss_function": "MultiClass",
            "random_seed": 42,
            "verbose": False,
        }

        scores, avg_iterations = k_fold_cross_validation(
            sample_pool,
            model_config,
            fold_count=3,
        )

        assert isinstance(scores, pd.DataFrame)
        assert isinstance(avg_iterations, int)
        assert avg_iterations > 0


class TestFitModel:
    """Tests for fit_model function."""

    @pytest.fixture
    def sample_pool(self) -> Pool:
        """Create a sample Pool for model fitting."""
        np.random.seed(42)
        n_samples = 100
        features = pd.DataFrame({col: np.random.randn(n_samples) for col in PRE_CAMPAIGN_FEATURES})
        for cat_col in CATEGORICAL_FEATURES:
            features[cat_col] = np.random.randint(0, 5, size=n_samples)
        target = pd.Series(np.random.randint(0, 3, size=n_samples))

        cat_indices = [
            i for i, col in enumerate(PRE_CAMPAIGN_FEATURES) if col in CATEGORICAL_FEATURES
        ]
        return Pool(features, target, cat_features=cat_indices)

    def test_returns_trained_model(self, sample_pool: Pool) -> None:
        """Test that fit_model returns a trained CatBoost model."""
        model_config = {
            "iterations": 10,
            "loss_function": "MultiClass",
            "random_seed": 42,
            "verbose": False,
        }

        model = fit_model(sample_pool, model_config)

        assert model is not None
        assert model.tree_count_ > 0

    def test_respects_iteration_override(self, sample_pool: Pool) -> None:
        """Test that iterations parameter overrides config."""
        model_config = {
            "iterations": 50,
            "loss_function": "MultiClass",
            "random_seed": 42,
            "verbose": False,
        }

        model = fit_model(sample_pool, model_config, iterations=10)

        assert model.tree_count_ <= 10

    def test_model_can_predict(self, sample_pool: Pool) -> None:
        """Test that trained model can make predictions."""
        model_config = {
            "iterations": 10,
            "loss_function": "MultiClass",
            "random_seed": 42,
            "verbose": False,
        }

        model = fit_model(sample_pool, model_config)

        predictions = model.predict(sample_pool)
        assert len(predictions) == len(sample_pool.get_label())
