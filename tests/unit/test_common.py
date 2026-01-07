"""Unit tests for common utilities."""

import pytest

from src.common.constants import (
    CATEGORICAL_FEATURES,
    PRE_CAMPAIGN_FEATURES,
    PROFIT_PAYOFFS,
    TARGET_CLASSES,
)
from src.common.exceptions import (
    DataValidationError,
    ModelNotFoundError,
    PipelineError,
    PredictionError,
)
from src.common.schemas import (
    HealthResponse,
    ModelMetadata,
    PredictionRequest,
    PredictionResponse,
)


class TestConstants:
    """Tests for constants module."""

    def test_pre_campaign_features_count(self) -> None:
        """Verify correct number of pre-campaign features."""
        assert len(PRE_CAMPAIGN_FEATURES) == 67

    def test_pre_campaign_features_structure(self) -> None:
        """Verify feature naming structure."""
        # 20 g1 features + 20 g2 features + 27 c features = 67
        g1_features = [f for f in PRE_CAMPAIGN_FEATURES if f.startswith("g1_")]
        g2_features = [f for f in PRE_CAMPAIGN_FEATURES if f.startswith("g2_")]
        c_features = [f for f in PRE_CAMPAIGN_FEATURES if f.startswith("c_")]

        assert len(g1_features) == 20
        assert len(g2_features) == 20
        assert len(c_features) == 27

    def test_categorical_features(self) -> None:
        """Verify categorical features are defined correctly."""
        assert len(CATEGORICAL_FEATURES) == 5
        assert "c_5" in CATEGORICAL_FEATURES
        assert "c_24" in CATEGORICAL_FEATURES

    def test_target_classes(self) -> None:
        """Verify target class mapping."""
        assert len(TARGET_CLASSES) == 3
        assert TARGET_CLASSES[0] == "neither"
        assert TARGET_CLASSES[1] == "group_1"
        assert TARGET_CLASSES[2] == "group_2"

    def test_profit_payoffs(self) -> None:
        """Verify profit payoff values."""
        assert PROFIT_PAYOFFS["correct_target"] == 100
        assert PROFIT_PAYOFFS["wrong_target"] == -50
        assert PROFIT_PAYOFFS["neither_targeted"] == -100


class TestExceptions:
    """Tests for custom exceptions."""

    def test_pipeline_error(self) -> None:
        """Test base pipeline error."""
        error = PipelineError("Test error", {"key": "value"})
        assert "Test error" in str(error)
        assert error.details == {"key": "value"}

    def test_model_not_found_error(self) -> None:
        """Test model not found error."""
        error = ModelNotFoundError("v1.0.0")
        assert "v1.0.0" in str(error)
        assert error.version == "v1.0.0"

    def test_prediction_error(self) -> None:
        """Test prediction error."""
        error = PredictionError("Invalid input")
        assert "Prediction failed" in str(error)

    def test_data_validation_error(self) -> None:
        """Test data validation error."""
        error = DataValidationError("Missing features", invalid_fields=["g1_1", "g1_2"])
        assert "Data validation failed" in str(error)
        assert error.invalid_fields == ["g1_1", "g1_2"]


class TestSchemas:
    """Tests for Pydantic schemas."""

    def test_prediction_request_valid(self, sample_feature_dict: dict[str, float]) -> None:
        """Test valid prediction request."""
        request = PredictionRequest(**sample_feature_dict)
        assert request.g1_1 == sample_feature_dict["g1_1"]

    def test_prediction_request_to_feature_dict(
        self, sample_feature_dict: dict[str, float]
    ) -> None:
        """Test conversion to feature dict."""
        request = PredictionRequest(**sample_feature_dict)
        result = request.to_feature_dict()
        assert len(result) == 67
        assert result["g1_1"] == sample_feature_dict["g1_1"]

    def test_prediction_request_to_feature_list(
        self, sample_feature_dict: dict[str, float]
    ) -> None:
        """Test conversion to feature list."""
        request = PredictionRequest(**sample_feature_dict)
        result = request.to_feature_list()
        assert len(result) == 67

    def test_prediction_response_valid(self) -> None:
        """Test valid prediction response."""
        response = PredictionResponse(
            prediction=1,
            probabilities={"0": 0.1, "1": 0.7, "2": 0.2},
            interpretation="Group 1 predicted most profitable",
            expected_profit=100.0,
            model_version="v1.0.0",
        )
        assert response.prediction == 1
        assert response.model_version == "v1.0.0"

    def test_prediction_response_invalid_probabilities(self) -> None:
        """Test that invalid probabilities raise error."""
        with pytest.raises(ValueError, match="Probabilities must sum to 1"):
            PredictionResponse(
                prediction=1,
                probabilities={"0": 0.5, "1": 0.5, "2": 0.5},  # Sum > 1
                interpretation="Test",
                expected_profit=0.0,
                model_version="v1.0.0",
            )

    def test_health_response(self) -> None:
        """Test health response schema."""
        response = HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version="v1.0.0",
        )
        assert response.status == "healthy"
        assert response.model_loaded is True

    def test_model_metadata(self) -> None:
        """Test model metadata schema."""
        from datetime import datetime

        metadata = ModelMetadata(
            version="v1.0.0",
            created_at=datetime.utcnow(),
            accuracy=0.59,
            profit_lift=6.32,
            profitable_targeting_accuracy=0.77,
            training_rows=5000,
            test_rows=1324,
            model_path="gs://bucket/models/v1.0.0/model.cbm",
            metadata_path="gs://bucket/models/v1.0.0/metadata.json",
        )
        assert metadata.version == "v1.0.0"
        assert metadata.accuracy == 0.59
        assert len(metadata.features) == 67
