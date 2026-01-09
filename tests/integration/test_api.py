"""Integration tests for Litestar application."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from litestar.testing import TestClient

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.serving.app import create_app
from src.serving.predictor import VertexAIPredictor


@pytest.fixture
def mock_predictor() -> MagicMock:
    """Create a mock predictor that returns realistic predictions."""
    mock = MagicMock(spec=VertexAIPredictor)
    mock.is_loaded = True
    mock.model_name = "test-model-v1"
    mock.metadata = {
        "display_name": "test-model-v1",
        "resource_name": "projects/test/locations/eu-west3/models/123",
        "version_id": "1",
        "create_time": "2024-01-01T00:00:00Z",
        "labels": {},
    }
    mock.predict.return_value = [{
        "prediction": 1,
        "probabilities": {"0": 0.1, "1": 0.7, "2": 0.2},
    }]
    return mock


@pytest.fixture
def mock_predictor_not_loaded() -> MagicMock:
    """Create a mock predictor that simulates no model loaded."""
    mock = MagicMock(spec=VertexAIPredictor)
    mock.is_loaded = False
    mock.model_name = None
    return mock


@pytest.fixture
def test_client(mock_predictor: MagicMock):
    """Create Litestar test client with mocked predictor."""
    with patch("src.serving.app.VertexAIPredictor", return_value=mock_predictor):
        with patch.object(mock_predictor, "load_model"):
            app = create_app()
            with TestClient(app) as client:
                yield client


@pytest.fixture
def test_client_no_model(mock_predictor_not_loaded: MagicMock):
    """Create test client without loaded model."""
    with patch("src.serving.app.VertexAIPredictor", return_value=mock_predictor_not_loaded):
        with patch.object(mock_predictor_not_loaded, "load_model"):
            app = create_app()
            with TestClient(app) as client:
                yield client


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_check_with_model(self, test_client: TestClient) -> None:
        """Test health check with loaded model."""
        response = test_client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["model_name"] == "test-model-v1"

    def test_health_check_without_model(
        self, test_client_no_model: TestClient
    ) -> None:
        """Test health check without model."""
        response = test_client_no_model.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["model_loaded"] is False


class TestRootEndpoint:
    """Tests for / endpoint."""

    def test_root(self, test_client: TestClient) -> None:
        """Test root endpoint returns API info."""
        response = test_client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "health" in data


class TestPredictBatchEndpoint:
    """Tests for /predict/batch endpoint."""

    def test_predict_batch_success(
        self, test_client: TestClient, mock_predictor: MagicMock
    ) -> None:
        """Test successful batch prediction."""
        # Setup mock to return 3 predictions
        mock_predictor.predict.return_value = [
            {"prediction": 1, "probabilities": {"0": 0.1, "1": 0.7, "2": 0.2}},
            {"prediction": 0, "probabilities": {"0": 0.8, "1": 0.1, "2": 0.1}},
            {"prediction": 2, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}},
        ]

        features = [{col: 0.0 for col in PRE_CAMPAIGN_FEATURES} for _ in range(3)]
        payload = {"predictions": features}

        response = test_client.post("/predict/batch", json=payload)

        # Litestar returns 201 Created for POST requests
        assert response.status_code == 201
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 3

    def test_predict_batch_single_sample(
        self, test_client: TestClient, mock_predictor: MagicMock
    ) -> None:
        """Test batch prediction with single sample."""
        mock_predictor.predict.return_value = [
            {"prediction": 1, "probabilities": {"0": 0.1, "1": 0.7, "2": 0.2}},
        ]

        features = [{col: 0.0 for col in PRE_CAMPAIGN_FEATURES}]
        payload = {"predictions": features}

        response = test_client.post("/predict/batch", json=payload)

        # Litestar returns 201 Created for POST requests
        assert response.status_code == 201
        data = response.json()
        assert len(data["predictions"]) == 1

    def test_predict_batch_exceeds_max_size(
        self, test_client: TestClient
    ) -> None:
        """Test batch prediction fails when exceeding max size."""
        features = [{col: 0.0 for col in PRE_CAMPAIGN_FEATURES} for _ in range(101)]
        payload = {"predictions": features}

        response = test_client.post("/predict/batch", json=payload)

        assert response.status_code == 400

    def test_predict_batch_without_model(
        self, test_client_no_model: TestClient
    ) -> None:
        """Test batch prediction fails without loaded model."""
        features = [{col: 0.0 for col in PRE_CAMPAIGN_FEATURES}]
        payload = {"predictions": features}

        response = test_client_no_model.post("/predict/batch", json=payload)

        assert response.status_code == 503


class TestPredictDemoEndpoint:
    """Tests for /predict/demo endpoint."""

    def test_predict_demo_success(
        self, test_client: TestClient, mock_predictor: MagicMock
    ) -> None:
        """Test demo prediction returns valid response."""
        mock_predictor.predict.return_value = [
            {"prediction": 1, "probabilities": {"0": 0.1, "1": 0.7, "2": 0.2}},
        ]

        response = test_client.get("/predict/demo")

        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "probabilities" in data

    def test_predict_demo_without_model(
        self, test_client_no_model: TestClient
    ) -> None:
        """Test demo prediction fails without model."""
        response = test_client_no_model.get("/predict/demo")

        assert response.status_code == 503


class TestModelInfoEndpoint:
    """Tests for /model/info endpoint."""

    def test_get_model_info_success(
        self, test_client: TestClient, mock_predictor: MagicMock
    ) -> None:
        """Test model info returns metadata."""
        response = test_client.get("/model/info")

        assert response.status_code == 200
        data = response.json()
        assert "display_name" in data
        assert data["display_name"] == "test-model-v1"

    def test_get_model_info_without_model(
        self, test_client_no_model: TestClient
    ) -> None:
        """Test model info fails without loaded model."""
        response = test_client_no_model.get("/model/info")

        assert response.status_code == 503


class TestSchemaEndpoint:
    """Tests for OpenAPI schema (Litestar uses /schema)."""

    def test_schema_available(self, test_client: TestClient) -> None:
        """Test OpenAPI schema is available."""
        response = test_client.get("/schema")

        assert response.status_code == 200
