"""Pydantic schemas for request/response validation.

These schemas define the data contracts between all components of the ML pipeline.
"""

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.common.constants import (
    CATEGORICAL_FEATURES,
    PRE_CAMPAIGN_FEATURES,
    TARGET_CLASSES,
)


class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint.

    Contains all 67 pre-campaign features required for prediction.
    """

    model_config = ConfigDict(extra="forbid")

    # Group 1 features (g1_1 through g1_20)
    g1_1: float
    g1_2: float
    g1_3: float
    g1_4: float
    g1_5: float
    g1_6: float
    g1_7: float
    g1_8: float
    g1_9: float
    g1_10: float
    g1_11: float
    g1_12: float
    g1_13: float
    g1_14: float
    g1_15: float
    g1_16: float
    g1_17: float
    g1_18: float
    g1_19: float
    g1_20: float

    # Group 2 features (g2_1 through g2_20)
    g2_1: float
    g2_2: float
    g2_3: float
    g2_4: float
    g2_5: float
    g2_6: float
    g2_7: float
    g2_8: float
    g2_9: float
    g2_10: float
    g2_11: float
    g2_12: float
    g2_13: float
    g2_14: float
    g2_15: float
    g2_16: float
    g2_17: float
    g2_18: float
    g2_19: float
    g2_20: float

    # Comparison features (c_1 through c_27)
    c_1: float
    c_2: float
    c_3: float
    c_4: float
    c_5: float  # Categorical
    c_6: float  # Categorical
    c_7: float  # Categorical
    c_8: float  # Categorical
    c_9: float
    c_10: float
    c_11: float
    c_12: float
    c_13: float
    c_14: float
    c_15: float
    c_16: float
    c_17: float
    c_18: float
    c_19: float
    c_20: float
    c_21: float
    c_22: float
    c_23: float
    c_24: float  # Categorical
    c_25: float
    c_26: float
    c_27: float

    def to_feature_dict(self) -> dict[str, float]:
        """Convert to dictionary with feature names as keys."""
        return {feat: getattr(self, feat) for feat in PRE_CAMPAIGN_FEATURES}

    def to_feature_list(self) -> list[float]:
        """Convert to list of feature values in standard order."""
        return [getattr(self, feat) for feat in PRE_CAMPAIGN_FEATURES]


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""

    model_config = ConfigDict(extra="forbid")

    prediction: Annotated[int, Field(ge=0, le=2, description="Predicted class (0, 1, or 2)")]
    probabilities: Annotated[
        dict[str, float], Field(description="Probability for each class")
    ]
    interpretation: Annotated[str, Field(description="Human-readable prediction interpretation")]
    expected_profit: Annotated[float, Field(description="Expected profit based on prediction")]
    model_version: Annotated[str, Field(description="Version of the model used")]
    timestamp: Annotated[datetime, Field(default_factory=datetime.utcnow)]

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(cls, v: dict[str, float]) -> dict[str, float]:
        """Ensure probabilities sum to approximately 1."""
        total = sum(v.values())
        if not 0.99 <= total <= 1.01:
            raise ValueError(f"Probabilities must sum to 1, got {total}")
        return v


class DemoPredictionResponse(PredictionResponse):
    """Extended response schema for demo endpoint with input sample."""

    input_sample: Annotated[
        dict[str, float], Field(description="Input features used for prediction")
    ]


class BatchPredictionRequest(BaseModel):
    """Request schema for batch prediction endpoint."""

    model_config = ConfigDict(extra="forbid")

    predictions: Annotated[
        list[PredictionRequest],
        Field(min_length=1, max_length=100, description="List of prediction requests"),
    ]


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction endpoint."""

    model_config = ConfigDict(extra="forbid")

    predictions: list[PredictionResponse]
    total_count: int
    model_version: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ModelMetadata(BaseModel):
    """Metadata for a trained model."""

    model_config = ConfigDict(extra="forbid")

    version: str
    created_at: datetime
    trained_by: str = "training-job"

    # Training metrics
    accuracy: float
    profit_lift: float
    profitable_targeting_accuracy: float

    # Training configuration
    training_rows: int
    test_rows: int
    features: list[str] = Field(default_factory=lambda: PRE_CAMPAIGN_FEATURES.copy())
    categorical_features: list[str] = Field(default_factory=lambda: CATEGORICAL_FEATURES.copy())

    # MLflow tracking
    mlflow_run_id: str | None = None
    mlflow_experiment_id: str | None = None

    # Model artifacts
    model_path: str
    metadata_path: str
    report_path: str | None = None


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""

    model_config = ConfigDict(extra="forbid")

    status: Annotated[str, Field(description="Health status: healthy or unhealthy")]
    model_loaded: bool
    model_version: str | None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ModelInfoResponse(BaseModel):
    """Response schema for model info endpoint."""

    model_config = ConfigDict(extra="forbid")

    version: str
    created_at: datetime
    accuracy: float
    profit_lift: float
    profitable_targeting_accuracy: float
    feature_count: int
    categorical_features: list[str]
    target_classes: dict[int, str] = Field(default_factory=lambda: TARGET_CLASSES.copy())


class ExampleRequest(BaseModel):
    """Schema for example request data."""

    model_config = ConfigDict(extra="forbid")

    description: str
    request: PredictionRequest


class ExamplesResponse(BaseModel):
    """Response schema for examples endpoint."""

    model_config = ConfigDict(extra="forbid")

    examples: list[ExampleRequest]
    total_features: int = len(PRE_CAMPAIGN_FEATURES)
    categorical_features: list[str] = Field(default_factory=lambda: CATEGORICAL_FEATURES.copy())
