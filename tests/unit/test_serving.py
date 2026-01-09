"""Unit tests for serving module."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.common.exceptions import PredictionError
from src.common.schemas import PredictionRequest, PredictionResponse
from src.config import Settings
from src.serving.predictor import VertexAIPredictor


class TestVertexAIPredictor:
    """Tests for VertexAIPredictor class."""

    @pytest.fixture
    def mock_settings(self) -> Settings:
        """Create mock settings for testing."""
        return Settings()

    @pytest.fixture
    def mock_catboost_model(self) -> MagicMock:
        """Create a mock CatBoost model."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[1]])
        mock_model.predict_proba.return_value = np.array([[0.1, 0.7, 0.2]])
        return mock_model

    @pytest.fixture
    def mock_predictor(
        self, mock_settings: Settings, mock_catboost_model: MagicMock
    ) -> VertexAIPredictor:
        """Create a mocked VertexAIPredictor without cloud calls."""
        predictor = VertexAIPredictor(settings=mock_settings)
        predictor._model = mock_catboost_model
        predictor._metadata = {
            "display_name": "test-model",
            "resource_name": "projects/test/locations/eu-west3/models/123",
            "version_id": "1",
            "create_time": "2024-01-01T00:00:00Z",
            "labels": {"env": "test"},
        }
        return predictor

    def test_is_loaded_false_initially(self, mock_settings: Settings) -> None:
        """Test is_loaded returns False before model is loaded."""
        predictor = VertexAIPredictor(settings=mock_settings)
        assert not predictor.is_loaded

    def test_is_loaded_true_after_loading(
        self, mock_predictor: VertexAIPredictor
    ) -> None:
        """Test is_loaded returns True after model is loaded."""
        assert mock_predictor.is_loaded

    def test_model_name_returns_display_name(
        self, mock_predictor: VertexAIPredictor
    ) -> None:
        """Test model_name property returns display name from metadata."""
        assert mock_predictor.model_name == "test-model"

    def test_metadata_property(self, mock_predictor: VertexAIPredictor) -> None:
        """Test metadata property returns stored metadata."""
        metadata = mock_predictor.metadata
        assert metadata["display_name"] == "test-model"
        assert metadata["version_id"] == "1"

    def test_predict_returns_results(
        self, mock_predictor: VertexAIPredictor
    ) -> None:
        """Test predict returns correctly formatted results."""
        features = [{col: 0.0 for col in PRE_CAMPAIGN_FEATURES}]

        results = mock_predictor.predict(features)

        assert len(results) == 1
        assert "prediction" in results[0]
        assert "probabilities" in results[0]
        assert results[0]["prediction"] == 1

    def test_predict_batch(self, mock_predictor: VertexAIPredictor) -> None:
        """Test prediction with multiple samples."""
        features = [{col: 0.0 for col in PRE_CAMPAIGN_FEATURES} for _ in range(3)]

        # Update mock to return batch results
        mock_predictor._model.predict.return_value = np.array([[1], [2], [0]])
        mock_predictor._model.predict_proba.return_value = np.array([
            [0.1, 0.7, 0.2],
            [0.1, 0.2, 0.7],
            [0.8, 0.1, 0.1],
        ])

        results = mock_predictor.predict(features)

        assert len(results) == 3
        assert results[0]["prediction"] == 1
        assert results[1]["prediction"] == 2
        assert results[2]["prediction"] == 0

    def test_predict_raises_when_not_loaded(
        self, mock_settings: Settings
    ) -> None:
        """Test that predict raises error when model not loaded."""
        predictor = VertexAIPredictor(settings=mock_settings)
        features = [{col: 0.0 for col in PRE_CAMPAIGN_FEATURES}]

        with pytest.raises(PredictionError, match="Model not loaded"):
            predictor.predict(features)

    def test_load_model_initializes_vertex_ai(
        self, mock_settings: Settings
    ) -> None:
        """Test that load_model initializes Vertex AI and downloads model."""
        predictor = VertexAIPredictor(settings=mock_settings)

        with patch("src.serving.predictor.aiplatform") as mock_aiplatform:
            with patch("src.serving.predictor.storage") as mock_storage:
                with patch("src.serving.predictor.CatBoostClassifier") as mock_cb:
                    # Setup mocks
                    mock_model = MagicMock()
                    mock_model.display_name = "test-model"
                    mock_model.resource_name = "projects/test/models/123"
                    mock_model.version_id = "1"
                    mock_model.create_time = None
                    mock_model.labels = {}
                    mock_model.artifact_uri = "gs://bucket/path"
                    mock_aiplatform.Model.return_value = mock_model

                    mock_client = MagicMock()
                    mock_bucket = MagicMock()
                    mock_blob = MagicMock()
                    mock_storage.Client.return_value = mock_client
                    mock_client.bucket.return_value = mock_bucket
                    mock_bucket.blob.return_value = mock_blob

                    mock_cb_instance = MagicMock()
                    mock_cb.return_value = mock_cb_instance

                    predictor.load_model()

                    # Verify Vertex AI was initialized
                    mock_aiplatform.init.assert_called_once()
                    # Verify model was loaded
                    mock_cb_instance.load_model.assert_called_once()


class TestPredictionRequest:
    """Tests for PredictionRequest schema in src.common.schemas."""

    def test_valid_request(self) -> None:
        """Test creating valid request with all features."""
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
    """Tests for PredictionResponse schema in src.common.schemas."""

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
