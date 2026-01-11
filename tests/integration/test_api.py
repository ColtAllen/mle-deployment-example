"""Integration tests for Litestar application."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from litestar import Litestar
from litestar.di import Provide
from litestar.testing import TestClient

from src.serving.routes.health import HealthController
from src.serving.routes.predict import PredictController
from src.serving.schemas import get_pre_campaign_features


@pytest.fixture
def mock_catboost_model():
    """Create a mock CatBoost model."""
    mock = MagicMock()
    mock.predict.return_value = np.array([[1]])
    mock.predict_proba.return_value = np.array([[0.1, 0.7, 0.2]])
    return mock


@pytest.fixture
def test_app_no_model():
    """Create test app without model."""
    from src.serving.exceptions import ModelNotFoundError

    async def get_model():
        raise ModelNotFoundError("Model not loaded")

    async def get_model_optional():
        return None

    from src.serving.app import model_not_found_handler

    app = Litestar(
        route_handlers=[HealthController, PredictController],
        dependencies={
            "model": Provide(get_model),
            "model_optional": Provide(get_model_optional),
        },
        exception_handlers={
            ModelNotFoundError: model_not_found_handler,
        },
    )
    return app


@pytest.fixture
def test_client_no_model(test_app_no_model):
    """Create test client without model."""
    with TestClient(test_app_no_model) as client:
        yield client


@pytest.mark.integration
class TestRootEndpoint:
    """Tests for / endpoint."""

    def test_root_returns_api_info(self, test_client_no_model):
        """Test root endpoint returns API info."""
        response = test_client_no_model.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "health" in data
        assert "docs" in data


@pytest.mark.integration
class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_check_without_model(self, test_client_no_model):
        """Test health check without model returns degraded."""
        response = test_client_no_model.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["model_loaded"] is False


@pytest.mark.integration
class TestPredictBatchEndpoint:
    """Tests for /predict/batch endpoint."""

    def test_predict_batch_without_model(self, test_client_no_model):
        """Test batch prediction fails without loaded model."""
        features = [dict.fromkeys(get_pre_campaign_features(), 0.0)]
        payload = {"predictions": features}

        response = test_client_no_model.post("/predict/batch", json=payload)

        assert response.status_code == 503


@pytest.mark.integration
class TestPredictDemoEndpoint:
    """Tests for /predict/demo endpoint."""

    def test_predict_demo_without_model(self, test_client_no_model):
        """Test demo prediction fails without model."""
        response = test_client_no_model.get("/predict/demo")

        assert response.status_code == 503


@pytest.mark.integration
class TestSchemaEndpoint:
    """Tests for OpenAPI schema."""

    def test_schema_available(self, test_client_no_model):
        """Test OpenAPI schema is available."""
        response = test_client_no_model.get("/schema")

        assert response.status_code == 200
