"""msgspec schemas for the serving module."""

import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import msgspec

from src.common.config import load_config

DEMO_FEATURES_PATH = Path(__file__).parent / "demo_features.json"


@lru_cache
def get_pre_campaign_features() -> list[str]:
    """Load feature names from demo_features.json."""
    with DEMO_FEATURES_PATH.open() as f:
        return list(json.load(f).keys())


@lru_cache
def get_target_classes() -> dict[int, str]:
    """Load target class mappings from config."""
    return load_config().training.target_classes


class PredictionRequest(msgspec.Struct):
    """Request schema for prediction endpoint.

    Uses a features dict for simplicity instead of 67 individual fields.
    """

    features: dict[str, float]

    def __post_init__(self) -> None:
        """Validate required features are present."""
        expected = get_pre_campaign_features()
        missing = set(expected) - set(self.features.keys())
        if missing:
            raise ValueError(f"Missing required features: {sorted(missing)}")
        extra = set(self.features.keys()) - set(expected)
        if extra:
            raise ValueError(f"Unknown features: {sorted(extra)}")


class PredictionResponse(msgspec.Struct):
    """Prediction response with metadata."""

    prediction: int
    interpretation: str
    model_version: str | None = None
    timestamp: str = msgspec.field(default_factory=lambda: datetime.now(UTC).isoformat())

    @classmethod
    def from_prediction(
        cls,
        *,
        prediction: int,
        model_version: str | None = None,
    ) -> "PredictionResponse":
        """Create response from prediction value.

        Args:
            prediction: Predicted class (0, 1, or 2)
            model_version: Optional model version string

        Returns:
            PredictionResponse with interpretation
        """
        interpretation = get_target_classes().get(prediction, f"unknown_class_{prediction}")
        return cls(
            prediction=prediction,
            interpretation=interpretation,
            model_version=model_version,
        )


class BatchPredictionRequest(msgspec.Struct):
    """Request schema for batch predictions."""

    predictions: list[dict[str, float]]


class BatchPredictionResponse(msgspec.Struct):
    """Response schema for batch predictions."""

    predictions: list[PredictionResponse]


class HealthResponse(msgspec.Struct):
    """Health check response."""

    status: str
    model_loaded: bool
    model_name: str | None = None


class ModelInfoResponse(msgspec.Struct):
    """Model metadata response."""

    display_name: str
    resource_name: str
    version_id: str | None = None
    create_time: str | None = None
    labels: dict[str, str] = msgspec.field(default_factory=dict)


class ErrorResponse(msgspec.Struct):
    """Error response schema."""

    error: str
    message: str
