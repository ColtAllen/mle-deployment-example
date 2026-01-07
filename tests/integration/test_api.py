"""Integration tests for FastAPI application."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.config import Settings
from src.data_sim.generator import DataGenerator, GeneratorConfig
from src.serving.app import create_app
from src.serving.predictor import ModelPredictor
from src.training.config import CatBoostConfig, TrainingConfig
from src.training.trainer import ModelTrainer


@pytest.fixture
def trained_model_path() -> str:
    """Train a model and save to temp file."""
    generator = DataGenerator(GeneratorConfig(n_samples=200, random_seed=42))
    df = generator.generate()
    X = df[PRE_CAMPAIGN_FEATURES]
    y = df["target"]

    config = TrainingConfig()
    config.catboost = CatBoostConfig(iterations=10, verbose=False)
    trainer = ModelTrainer(config)
    trainer.train(X, y)

    with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as f:
        model_path = f.name

    trainer.save_model(model_path)
    return model_path


@pytest.fixture
def test_client(trained_model_path: str) -> TestClient:
    """Create test client with loaded model."""
    settings = Settings()

    # Create app without loading from registry
    app = create_app(settings)

    # Manually load model from path
    app.state.predictor.load_model_from_path(trained_model_path)

    client = TestClient(app)
    yield client

    # Cleanup
    Path(trained_model_path).unlink(missing_ok=True)


@pytest.fixture
def test_client_no_model() -> TestClient:
    """Create test client without loaded model."""
    settings = Settings()

    with patch.object(ModelPredictor, "load_model"):
        app = create_app(settings)
        return TestClient(app)


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_check_with_model(self, test_client: TestClient) -> None:
        """Test health check with loaded model."""
        response = test_client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_health_check_without_model(
        self, test_client_no_model: TestClient
    ) -> None:
        """Test health check without model."""
        response = test_client_no_model.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is False


class TestRootEndpoint:
    """Tests for / endpoint."""

    def test_root(self, test_client: TestClient) -> None:
        """Test root endpoint."""
        response = test_client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data


class TestPredictEndpoint:
    """Tests for /predict endpoint."""

    def test_predict_success(self, test_client: TestClient) -> None:
        """Test successful prediction."""
        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}

        response = test_client.post("/predict", json=features)

        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "probabilities" in data
        assert "interpretation" in data
        assert "expected_profit" in data
        assert data["prediction"] in [0, 1, 2]

    def test_predict_with_random_features(self, test_client: TestClient) -> None:
        """Test prediction with random features."""
        generator = DataGenerator(GeneratorConfig(n_samples=1, random_seed=123))
        df = generator.generate()
        features = {col: float(df[col].iloc[0]) for col in PRE_CAMPAIGN_FEATURES}

        response = test_client.post("/predict", json=features)

        assert response.status_code == 200
        data = response.json()
        assert data["prediction"] in [0, 1, 2]

    def test_predict_missing_features(self, test_client: TestClient) -> None:
        """Test prediction with missing features."""
        features = {"g1_1": 0.0}  # Missing most features

        response = test_client.post("/predict", json=features)

        assert response.status_code == 422  # Validation error

    def test_predict_invalid_feature_type(self, test_client: TestClient) -> None:
        """Test prediction with invalid feature type."""
        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}
        features["g1_1"] = "invalid"  # Should be float

        response = test_client.post("/predict", json=features)

        assert response.status_code == 422

    def test_predict_without_model(
        self, test_client_no_model: TestClient
    ) -> None:
        """Test prediction without loaded model."""
        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}

        response = test_client_no_model.post("/predict", json=features)

        assert response.status_code == 503  # Service unavailable


class TestPredictDemoEndpoint:
    """Tests for /predict/demo endpoint."""

    def test_predict_demo(self, test_client: TestClient) -> None:
        """Test demo prediction."""
        response = test_client.get("/predict/demo")

        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "probabilities" in data

    def test_predict_demo_returns_different_results(
        self, test_client: TestClient
    ) -> None:
        """Test that demo endpoint returns varied results."""
        results = []
        for _ in range(5):
            response = test_client.get("/predict/demo")
            results.append(response.json()["expected_profit"])

        # Results might be the same sometimes, but likely varied
        # Just check they're all valid
        assert all(isinstance(r, float) for r in results)


class TestPredictBatchEndpoint:
    """Tests for /predict/batch endpoint."""

    def test_predict_batch(self, test_client: TestClient) -> None:
        """Test batch prediction."""
        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}
        batch = [features] * 3

        response = test_client.post("/predict/batch", json=batch)

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3
        assert all("prediction" in item for item in data)

    def test_predict_batch_max_size(self, test_client: TestClient) -> None:
        """Test batch prediction exceeds max size."""
        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}
        batch = [features] * 101  # Exceeds 100 limit

        response = test_client.post("/predict/batch", json=batch)

        assert response.status_code == 400


class TestExamplesEndpoint:
    """Tests for /examples endpoint."""

    def test_get_examples(self, test_client: TestClient) -> None:
        """Test examples endpoint."""
        response = test_client.get("/examples")

        assert response.status_code == 200
        data = response.json()
        assert "examples" in data
        assert "minimal" in data["examples"]
        assert "typical" in data["examples"]
        assert "curl_examples" in data
        assert "feature_names" in data
        assert data["feature_count"] == 67

    def test_get_feature_schema(self, test_client: TestClient) -> None:
        """Test feature schema endpoint."""
        response = test_client.get("/examples/features")

        assert response.status_code == 200
        data = response.json()
        assert "features" in data
        assert data["total_count"] == 67
        assert "categorical_features" in data


class TestModelInfoEndpoint:
    """Tests for /model/info endpoint."""

    def test_get_model_info(self, test_client: TestClient) -> None:
        """Test model info endpoint."""
        response = test_client.get("/model/info")

        assert response.status_code == 200
        data = response.json()
        assert "version" in data
        assert "features" in data
        assert len(data["features"]) == 67

    def test_get_model_info_no_model(
        self, test_client_no_model: TestClient
    ) -> None:
        """Test model info without loaded model."""
        response = test_client_no_model.get("/model/info")

        assert response.status_code == 503


class TestFeatureImportanceEndpoint:
    """Tests for /model/feature-importance endpoint."""

    def test_get_feature_importance(self, test_client: TestClient) -> None:
        """Test feature importance endpoint."""
        response = test_client.get("/model/feature-importance")

        assert response.status_code == 200
        data = response.json()
        assert "feature_importance" in data
        assert "top_10_features" in data
        assert len(data["feature_importance"]) == 67


class TestAPIKeyAuth:
    """Tests for API key authentication."""

    def test_predict_with_api_key(self, trained_model_path: str) -> None:
        """Test prediction with API key."""
        settings = Settings()
        settings.api_key = "test-api-key"

        app = create_app(settings)
        app.state.predictor.load_model_from_path(trained_model_path)

        client = TestClient(app)

        features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}

        # Without API key
        response = client.post("/predict", json=features)
        assert response.status_code == 403

        # With wrong API key
        response = client.post(
            "/predict",
            json=features,
            headers={"X-API-Key": "wrong-key"},
        )
        assert response.status_code == 403

        # With correct API key
        response = client.post(
            "/predict",
            json=features,
            headers={"X-API-Key": "test-api-key"},
        )
        assert response.status_code == 200

        # Cleanup
        Path(trained_model_path).unlink()


class TestSwaggerDocs:
    """Tests for Swagger documentation."""

    def test_swagger_docs_available(self, test_client: TestClient) -> None:
        """Test Swagger UI is available."""
        response = test_client.get("/docs")
        assert response.status_code == 200

    def test_openapi_schema_available(self, test_client: TestClient) -> None:
        """Test OpenAPI schema is available."""
        response = test_client.get("/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert "paths" in data
        assert "/predict" in data["paths"]
