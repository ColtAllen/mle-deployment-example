"""Tests for src/serving modules."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from litestar.exceptions import HTTPException

from src.serving.exceptions import PredictionError
from src.serving.predictor import load_model_from_gcs, predict
from src.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    get_demo_features,
    get_pre_campaign_features,
    get_target_classes,
)


@pytest.mark.unit
class TestGetDemoFeatures:
    """Tests for get_demo_features function."""

    def test_returns_67_features(self):
        """Return dict of 67 pre-campaign feature values."""
        features = get_demo_features()

        assert len(features) == 67
        assert "g1_1" in features
        assert "g2_20" in features
        assert "c_27" in features
        assert isinstance(features["g1_1"], float)


@pytest.mark.unit
class TestGetPreCampaignFeatures:
    """Tests for get_pre_campaign_features function."""

    def test_returns_67_features(self):
        """Return tuple of 67 pre-campaign feature names."""
        features = get_pre_campaign_features()

        assert len(features) == 67
        assert "g1_1" in features
        assert "g2_20" in features
        assert "c_27" in features

    def test_excludes_post_campaign(self):
        """Does not include post-campaign features."""
        features = get_pre_campaign_features()

        # Post-campaign features should not be present
        assert "g1_21" not in features
        assert "g2_21" not in features
        assert "c_28" not in features


@pytest.mark.unit
class TestGetTargetClasses:
    """Tests for get_target_classes function."""

    def test_returns_class_mapping(self):
        """Return dict mapping class indices to names."""
        classes = get_target_classes()

        assert isinstance(classes, dict)
        assert 0 in classes
        assert 1 in classes
        assert 2 in classes


@pytest.mark.unit
class TestPredictionResponse:
    """Tests for PredictionResponse schema."""

    def test_valid_response(self):
        """Create valid response with required fields."""
        response = PredictionResponse(prediction=1, interpretation="group_1")

        assert response.prediction == 1
        assert response.interpretation == "group_1"
        assert response.timestamp is not None

    def test_from_prediction_factory(self):
        """Factory method creates response from prediction value."""
        response = PredictionResponse.from_prediction(prediction=1, model_version="v1.0")

        assert response.prediction == 1
        assert response.model_version == "v1.0"
        # Interpretation comes from get_target_classes()
        assert isinstance(response.interpretation, str)


@pytest.mark.unit
class TestBatchSchemas:
    """Tests for batch prediction schemas."""

    def test_batch_request_accepts_list(self):
        """BatchPredictionRequest accepts list of feature dicts."""
        request = BatchPredictionRequest(predictions=[{"g1_1": 1.0}, {"g1_1": 2.0}])

        assert len(request.predictions) == 2

    def test_batch_response_accepts_list(self):
        """BatchPredictionResponse accepts list of responses."""
        responses = [
            PredictionResponse(prediction=0, interpretation="neither"),
            PredictionResponse(prediction=1, interpretation="group_1"),
        ]
        batch = BatchPredictionResponse(predictions=responses)

        assert len(batch.predictions) == 2


@pytest.mark.unit
class TestHealthResponse:
    """Tests for HealthResponse schema."""

    def test_healthy_status(self):
        """Create healthy status response."""
        response = HealthResponse(status="healthy", model_loaded=True)

        assert response.status == "healthy"
        assert response.model_loaded is True

    def test_degraded_status(self):
        """Create degraded status response."""
        response = HealthResponse(status="degraded", model_loaded=False)

        assert response.status == "degraded"
        assert response.model_loaded is False


@pytest.mark.unit
class TestErrorResponse:
    """Tests for ErrorResponse schema."""

    def test_error_response(self):
        """Create error response with type and message."""
        response = ErrorResponse(error="ModelError", message="Model not found")

        assert response.error == "ModelError"
        assert response.message == "Model not found"


@pytest.mark.unit
class TestPredictionError:
    """Tests for PredictionError exception."""

    def test_prefixes_message(self):
        """Prefix message with 'Prediction failed:'."""
        error = PredictionError("Invalid input")

        assert "Prediction failed:" in str(error)
        assert "Invalid input" in str(error)

    def test_inherits_exception(self):
        """Inherit from Exception."""
        error = PredictionError("Error")

        assert isinstance(error, Exception)


@pytest.mark.unit
class TestLoadModelFromGCS:
    """Tests for load_model_from_gcs function."""

    @patch("src.serving.predictor.CatBoost")
    @patch("src.serving.predictor.GCSClient")
    def test_downloads_and_loads_model(self, mock_gcs_class, mock_cb):
        """Download model from GCS and load with CatBoost."""
        mock_gcs_client = MagicMock()
        mock_gcs_class.from_uri.return_value = (mock_gcs_client, "path/model.cbm")

        mock_model = MagicMock()
        mock_cb.return_value = mock_model

        result = load_model_from_gcs("gs://bucket/path/model.cbm")

        mock_gcs_class.from_uri.assert_called_once_with("gs://bucket/path/model.cbm")
        mock_gcs_client.download_file.assert_called_once()
        mock_model.load_model.assert_called_once()
        assert result == mock_model


@pytest.mark.unit
class TestPredict:
    """Tests for predict function."""

    def test_returns_predictions_list(self):
        """Return list of prediction dicts with prediction."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[1]])

        features = [dict.fromkeys(get_pre_campaign_features(), 0.0)]
        results = predict(mock_model, features)

        assert len(results) == 1
        assert "prediction" in results[0]
        assert results[0]["prediction"] == 1

    def test_batch_predictions(self):
        """Handle batch predictions for multiple samples."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0], [1], [2]])

        features = [dict.fromkeys(get_pre_campaign_features(), 0.0) for _ in range(3)]
        results = predict(mock_model, features)

        assert len(results) == 3
        assert results[0]["prediction"] == 0
        assert results[1]["prediction"] == 1
        assert results[2]["prediction"] == 2

    def test_raises_prediction_error_on_failure(self):
        """Wrap exceptions in PredictionError."""
        mock_model = MagicMock()
        mock_model.predict.side_effect = Exception("Model error")

        features = [dict.fromkeys(get_pre_campaign_features(), 0.0)]

        with pytest.raises(PredictionError):
            predict(mock_model, features)

    def test_raises_prediction_error_on_missing_features(self):
        """Raise PredictionError when features are missing."""
        mock_model = MagicMock()

        features = [{"g1_1": 0.0}]  # Missing most features

        with pytest.raises(PredictionError, match="missing features"):
            predict(mock_model, features)

    def test_accepts_prediction_type_parameter(self):
        """Accept prediction_type parameter."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[1]])

        features = [dict.fromkeys(get_pre_campaign_features(), 0.0)]
        predict(mock_model, features, prediction_type="Probability")

        mock_model.predict.assert_called_once()
        call_kwargs = mock_model.predict.call_args[1]
        assert call_kwargs["prediction_type"] == "Probability"


@pytest.mark.unit
class TestAppDependencies:
    """Tests for app.py dependency providers."""

    def test_get_model_raises_when_not_loaded(self):
        """get_model raises HTTPException when model is None."""
        import src.serving.app as app_module

        original_model = app_module._model
        try:
            app_module._model = None

            import asyncio

            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(app_module.get_model())
            assert exc_info.value.status_code == 503
        finally:
            app_module._model = original_model

    def test_get_model_optional_returns_none(self):
        """get_model_optional returns None when model not loaded."""
        import src.serving.app as app_module

        original_model = app_module._model
        try:
            app_module._model = None

            import asyncio

            result = asyncio.run(app_module.get_model_optional())
            assert result is None
        finally:
            app_module._model = original_model

    def test_get_model_optional_returns_model(self):
        """get_model_optional returns model when loaded."""
        import src.serving.app as app_module

        original_model = app_module._model
        try:
            mock_model = MagicMock()
            app_module._model = mock_model

            import asyncio

            result = asyncio.run(app_module.get_model_optional())
            assert result == mock_model
        finally:
            app_module._model = original_model


@pytest.mark.unit
class TestExceptionHandlers:
    """Tests for exception handler functions."""

    def test_prediction_error_handler(self):
        """prediction_error_handler returns 500 response."""
        from src.serving.app import prediction_error_handler

        mock_request = MagicMock()
        exc = PredictionError("Prediction failed")

        response = prediction_error_handler(mock_request, exc)

        assert response.status_code == 500
        assert response.content is not None


@pytest.mark.unit
class TestCreateApp:
    """Tests for create_app factory function."""

    def test_returns_litestar_instance(self):
        """create_app returns Litestar application."""
        from litestar import Litestar

        from src.serving.app import create_app

        with patch("src.serving.app.load_config") as mock_config:
            mock_settings = MagicMock()
            mock_settings.vertex_ai.staging_bucket = "bucket"
            mock_settings.vertex_ai.model_gcs_path = "model"
            mock_config.return_value = mock_settings

            app = create_app(mock_settings)

            assert isinstance(app, Litestar)

    def test_accepts_settings_override(self):
        """create_app accepts settings parameter."""
        from litestar import Litestar

        from src.serving.app import create_app

        mock_settings = MagicMock()
        mock_settings.vertex_ai.staging_bucket = "test-bucket"
        mock_settings.vertex_ai.model_gcs_path = "catboost"

        app = create_app(mock_settings)

        assert isinstance(app, Litestar)
