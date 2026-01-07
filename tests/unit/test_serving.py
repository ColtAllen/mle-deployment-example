"""Unit tests for serving module."""

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.common.exceptions import ModelNotFoundError, PredictionError
from src.common.schemas import ModelMetadata, PredictionRequest, PredictionResponse
from src.data_sim.generator import DataGenerator, GeneratorConfig
from src.serving.predictor import ModelPredictor
from src.training.config import CatBoostConfig, TrainingConfig
from src.training.trainer import ModelTrainer


class TestModelPredictor:
    """Tests for ModelPredictor class."""

    @pytest.fixture
    def trained_model_path(self) -> str:
        """Train a model and save to temp file."""
        # Generate training data
        generator = DataGenerator(GeneratorConfig(n_samples=200, random_seed=42))
        df = generator.generate()
        X = df[PRE_CAMPAIGN_FEATURES]
        y = df["target"]

        # Train model
        config = TrainingConfig()
        config.catboost = CatBoostConfig(iterations=10, verbose=False)
        trainer = ModelTrainer(config)
        trainer.train(X, y)

        # Save model
        with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as f:
            model_path = f.name

        trainer.save_model(model_path)
        return model_path

    @pytest.fixture
    def sample_request(self) -> PredictionRequest:
        """Generate sample prediction request."""
        generator = DataGenerator(GeneratorConfig(n_samples=1, random_seed=42))
        df = generator.generate()
        features = {col: float(df[col].iloc[0]) for col in PRE_CAMPAIGN_FEATURES}
        return PredictionRequest(**features)

    def test_load_model_from_path(self, trained_model_path: str) -> None:
        """Test loading model from local file."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        assert predictor.is_loaded
        assert predictor.version == "local"

        # Cleanup
        Path(trained_model_path).unlink()

    def test_predict(
        self, trained_model_path: str, sample_request: PredictionRequest
    ) -> None:
        """Test prediction."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        response = predictor.predict(sample_request)

        assert isinstance(response, PredictionResponse)
        assert response.prediction in [0, 1, 2]
        assert len(response.probabilities) == 3
        assert abs(sum(float(p) for p in response.probabilities.values()) - 1.0) < 0.01
        assert response.interpretation
        assert response.expected_profit is not None

        # Cleanup
        Path(trained_model_path).unlink()

    def test_predict_without_model(self, sample_request: PredictionRequest) -> None:
        """Test that prediction fails without loaded model."""
        predictor = ModelPredictor()

        with pytest.raises((PredictionError, ModelNotFoundError)):
            predictor.predict(sample_request)

    def test_predict_batch(
        self, trained_model_path: str, sample_request: PredictionRequest
    ) -> None:
        """Test batch predictions."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        requests = [sample_request] * 5
        responses = predictor.predict_batch(requests)

        assert len(responses) == 5
        assert all(isinstance(r, PredictionResponse) for r in responses)

        # Cleanup
        Path(trained_model_path).unlink()

    def test_predict_from_dict(self, trained_model_path: str) -> None:
        """Test prediction from dictionary."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}
        response = predictor.predict_from_dict(features)

        assert isinstance(response, PredictionResponse)

        # Cleanup
        Path(trained_model_path).unlink()

    def test_is_loaded(self, trained_model_path: str) -> None:
        """Test is_loaded property."""
        predictor = ModelPredictor()
        assert not predictor.is_loaded

        predictor.load_model_from_path(trained_model_path)
        assert predictor.is_loaded

        # Cleanup
        Path(trained_model_path).unlink()

    def test_get_feature_importance(self, trained_model_path: str) -> None:
        """Test feature importance extraction."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        importance = predictor.get_feature_importance()

        assert len(importance) == 67
        assert all(isinstance(v, float) for v in importance.values())

        # Cleanup
        Path(trained_model_path).unlink()

    def test_health_check(self, trained_model_path: str) -> None:
        """Test health check response."""
        predictor = ModelPredictor()

        # Before loading
        health = predictor.health_check()
        assert health["model_loaded"] is False
        assert health["model_version"] is None

        # After loading
        predictor.load_model_from_path(trained_model_path)
        health = predictor.health_check()
        assert health["model_loaded"] is True
        assert health["model_version"] == "local"

        # Cleanup
        Path(trained_model_path).unlink()

    def test_interpretation_neither(self, trained_model_path: str) -> None:
        """Test interpretation for neither class."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        # Mock predict to return class 0
        proba = np.array([0.8, 0.1, 0.1])
        interpretation = predictor._generate_interpretation(0, proba)

        assert "Neither" in interpretation or "neither" in interpretation
        assert "80" in interpretation  # 80% confidence

        # Cleanup
        Path(trained_model_path).unlink()

    def test_interpretation_group(self, trained_model_path: str) -> None:
        """Test interpretation for group class."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        proba = np.array([0.1, 0.75, 0.15])
        interpretation = predictor._generate_interpretation(1, proba)

        assert "Group 1" in interpretation
        assert "75" in interpretation

        # Cleanup
        Path(trained_model_path).unlink()

    def test_expected_profit_calculation(self, trained_model_path: str) -> None:
        """Test expected profit calculation."""
        predictor = ModelPredictor()
        predictor.load_model_from_path(trained_model_path)

        # High probability of class 1
        proba = np.array([0.1, 0.8, 0.1])
        expected = predictor._calculate_expected_profit(proba)

        assert isinstance(expected, float)
        # With high prob of group 1, expected profit should be positive
        # (assuming correct target = $100, wrong = -$50, neither targeted = -$100)

        # Cleanup
        Path(trained_model_path).unlink()


class TestPredictionRequest:
    """Tests for PredictionRequest schema."""

    def test_valid_request(self) -> None:
        """Test creating valid request."""
        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}
        request = PredictionRequest(**features)

        assert request.g1_1 == 0.0
        assert len(request.to_feature_dict()) == 67

    def test_to_feature_dict(self) -> None:
        """Test conversion to feature dict."""
        features = {col: float(i) for i, col in enumerate(PRE_CAMPAIGN_FEATURES)}
        request = PredictionRequest(**features)

        result = request.to_feature_dict()

        assert len(result) == 67
        assert result["g1_1"] == 0.0
        assert result["c_27"] == 66.0

    def test_to_feature_list(self) -> None:
        """Test conversion to feature list."""
        features = {col: float(i) for i, col in enumerate(PRE_CAMPAIGN_FEATURES)}
        request = PredictionRequest(**features)

        result = request.to_feature_list()

        assert len(result) == 67
        assert result[0] == 0.0


class TestPredictionResponse:
    """Tests for PredictionResponse schema."""

    def test_valid_response(self) -> None:
        """Test creating valid response."""
        response = PredictionResponse(
            prediction=1,
            probabilities={"0": 0.2, "1": 0.6, "2": 0.2},
            interpretation="Group 1 predicted",
            expected_profit=50.0,
            model_version="v1.0.0",
        )

        assert response.prediction == 1
        assert response.model_version == "v1.0.0"

    def test_invalid_probabilities(self) -> None:
        """Test that invalid probabilities raise error."""
        with pytest.raises(ValueError, match="Probabilities must sum to 1"):
            PredictionResponse(
                prediction=1,
                probabilities={"0": 0.5, "1": 0.5, "2": 0.5},
                interpretation="Test",
                expected_profit=0.0,
                model_version="v1.0.0",
            )
