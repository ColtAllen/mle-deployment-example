"""Unit tests for training module."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.common.constants import CATEGORICAL_FEATURES, PRE_CAMPAIGN_FEATURES
from src.data_sim.generator import DataGenerator, GeneratorConfig
from src.training.config import CatBoostConfig, TrainingConfig
from src.training.data_loader import DataLoader
from src.training.evaluator import ModelEvaluator, ProfitMetrics
from src.training.trainer import ModelTrainer


class TestCatBoostConfig:
    """Tests for CatBoostConfig."""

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


class TestTrainingConfig:
    """Tests for TrainingConfig."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = TrainingConfig()
        assert config.test_size == 0.20
        assert config.random_state == 38
        assert len(config.categorical_features) == 5

    def test_catboost_initialization(self) -> None:
        """Test CatBoost config is properly initialized."""
        config = TrainingConfig()
        assert isinstance(config.catboost, CatBoostConfig)


class TestModelTrainer:
    """Tests for ModelTrainer class."""

    @pytest.fixture
    def sample_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Generate sample training data."""
        generator = DataGenerator(GeneratorConfig(n_samples=200, random_seed=42))
        df = generator.generate()
        X = df[PRE_CAMPAIGN_FEATURES]
        y = df["target"]
        return X, y

    def test_train_basic(self, sample_data: tuple[pd.DataFrame, pd.Series]) -> None:
        """Test basic model training."""
        X, y = sample_data
        config = TrainingConfig()
        config.catboost = CatBoostConfig(iterations=10, verbose=False)

        trainer = ModelTrainer(config)
        model = trainer.train(X, y)

        assert model is not None
        assert trainer.model is not None

    def test_train_with_validation(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test training with validation set."""
        X, y = sample_data
        X_train, X_val = X.iloc[:150], X.iloc[150:]
        y_train, y_val = y.iloc[:150], y.iloc[150:]

        config = TrainingConfig()
        config.catboost = CatBoostConfig(iterations=10, early_stopping_rounds=5)

        trainer = ModelTrainer(config)
        model = trainer.train(X_train, y_train, X_val, y_val)

        assert model is not None

    def test_predict(self, sample_data: tuple[pd.DataFrame, pd.Series]) -> None:
        """Test predictions."""
        X, y = sample_data
        config = TrainingConfig()
        config.catboost = CatBoostConfig(iterations=10)

        trainer = ModelTrainer(config)
        trainer.train(X, y)

        predictions = trainer.predict(X)

        assert len(predictions) == len(X)
        assert all(p in [0, 1, 2] for p in predictions)

    def test_predict_proba(self, sample_data: tuple[pd.DataFrame, pd.Series]) -> None:
        """Test probability predictions."""
        X, y = sample_data
        config = TrainingConfig()
        config.catboost = CatBoostConfig(iterations=10)

        trainer = ModelTrainer(config)
        trainer.train(X, y)

        proba = trainer.predict_proba(X)

        assert proba.shape == (len(X), 3)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predict_without_training(self) -> None:
        """Test that predict raises error without training."""
        trainer = ModelTrainer()
        X = pd.DataFrame(np.random.randn(10, 67), columns=PRE_CAMPAIGN_FEATURES)

        with pytest.raises(ValueError, match="Model not trained"):
            trainer.predict(X)

    def test_save_and_load_model(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test model saving and loading."""
        X, y = sample_data
        config = TrainingConfig()
        config.catboost = CatBoostConfig(iterations=10)

        trainer = ModelTrainer(config)
        trainer.train(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.cbm"
            trainer.save_model(model_path)

            assert model_path.exists()

            # Load in new trainer
            new_trainer = ModelTrainer()
            new_trainer.load_model(model_path)

            # Verify predictions match
            original_preds = trainer.predict(X)
            loaded_preds = new_trainer.predict(X)

            np.testing.assert_array_equal(original_preds, loaded_preds)

    def test_feature_importance(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test feature importance extraction."""
        X, y = sample_data
        config = TrainingConfig()
        config.catboost = CatBoostConfig(iterations=10)

        trainer = ModelTrainer(config)
        trainer.train(X, y)

        importance = trainer.feature_importance

        assert len(importance) == 67
        assert "feature" in importance.columns
        assert "importance" in importance.columns

    def test_categorical_features_handled(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test that categorical features are properly identified."""
        X, y = sample_data
        trainer = ModelTrainer()

        indices = trainer._get_categorical_indices(X.columns.tolist())

        assert len(indices) == len(CATEGORICAL_FEATURES)


class TestModelEvaluator:
    """Tests for ModelEvaluator class."""

    @pytest.fixture
    def sample_predictions(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate sample predictions."""
        np.random.seed(42)
        y_true = np.random.choice([0, 1, 2], size=100, p=[0.4, 0.3, 0.3])
        y_pred = np.random.choice([0, 1, 2], size=100, p=[0.4, 0.3, 0.3])
        return y_true, y_pred

    def test_evaluate_returns_metrics(
        self, sample_predictions: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Test that evaluate returns expected metrics."""
        y_true, y_pred = sample_predictions
        evaluator = ModelEvaluator()

        metrics = evaluator.evaluate(y_true, y_pred)

        assert "accuracy" in metrics
        assert "precision_macro" in metrics
        assert "recall_macro" in metrics
        assert "f1_macro" in metrics
        assert "total_profit" in metrics
        assert "profit_lift" in metrics
        assert "targeting_accuracy" in metrics

    def test_evaluate_accuracy_range(
        self, sample_predictions: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Test that accuracy is in valid range."""
        y_true, y_pred = sample_predictions
        evaluator = ModelEvaluator()

        metrics = evaluator.evaluate(y_true, y_pred)

        assert 0 <= metrics["accuracy"] <= 1

    def test_evaluate_perfect_predictions(self) -> None:
        """Test evaluation with perfect predictions."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_true, y_pred)

        assert metrics["accuracy"] == 1.0
        assert metrics["targeting_accuracy"] == 1.0

    def test_profit_calculation(self) -> None:
        """Test profit calculation logic."""
        # Perfect targeting on profitable campaigns
        y_true = np.array([1, 2, 1, 2])
        y_pred = np.array([1, 2, 1, 2])

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_true, y_pred)

        # 4 correct predictions at $100 each
        assert metrics["total_profit"] == 400

    def test_profit_calculation_wrong_target(self) -> None:
        """Test profit calculation with wrong targeting."""
        # All wrong targets on profitable campaigns
        y_true = np.array([1, 2, 1, 2])
        y_pred = np.array([2, 1, 2, 1])  # Swapped

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_true, y_pred)

        # 4 wrong predictions at -$50 each
        assert metrics["total_profit"] == -200

    def test_profit_calculation_neither_targeted(self) -> None:
        """Test profit calculation when targeting neither group incorrectly."""
        # Neither is profitable but we targeted anyway
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([1, 2, 1, 2])  # Targeted when shouldn't have

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_true, y_pred)

        # 4 wrong predictions at -$100 each
        assert metrics["total_profit"] == -400

    def test_compare_models(self) -> None:
        """Test model comparison."""
        y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])

        # Better model
        y_pred_new = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])

        # Worse model
        y_pred_current = np.array([1, 2, 0, 1, 2, 0, 1, 2, 0])

        evaluator = ModelEvaluator()
        comparison = evaluator.compare_models(y_true, y_pred_new, y_pred_current)

        assert comparison["is_better"] is True
        assert comparison["accuracy_improvement"] > 0

    def test_generate_report(
        self, sample_predictions: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Test report generation."""
        y_true, y_pred = sample_predictions
        evaluator = ModelEvaluator()

        report = evaluator.generate_report(y_true, y_pred, "v1.0.0")

        assert "Model Evaluation Report" in report
        assert "v1.0.0" in report
        assert "Accuracy" in report
        assert "Profit" in report


class TestDataLoader:
    """Tests for DataLoader class."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        """Generate sample DataFrame."""
        generator = DataGenerator(GeneratorConfig(n_samples=100, random_seed=42))
        return generator.generate()

    def test_load_from_dataframe(self, sample_df: pd.DataFrame) -> None:
        """Test loading data from DataFrame."""
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_from_dataframe(sample_df)

        # Check split sizes (80/20)
        assert len(X_train) == 80
        assert len(X_test) == 20
        assert len(y_train) == 80
        assert len(y_test) == 20

    def test_load_from_dataframe_features(self, sample_df: pd.DataFrame) -> None:
        """Test that correct features are selected."""
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_from_dataframe(sample_df)

        assert list(X_train.columns) == PRE_CAMPAIGN_FEATURES
        assert list(X_test.columns) == PRE_CAMPAIGN_FEATURES

    def test_load_from_dataframe_stratified(self, sample_df: pd.DataFrame) -> None:
        """Test that split is stratified."""
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_from_dataframe(sample_df)

        # Check that target distribution is roughly similar in train and test
        train_dist = y_train.value_counts(normalize=True).sort_index()
        test_dist = y_test.value_counts(normalize=True).sort_index()

        # Allow some variation due to small sample size
        for cls in [0, 1, 2]:
            if cls in train_dist.index and cls in test_dist.index:
                assert abs(train_dist[cls] - test_dist[cls]) < 0.15
