"""msgspec schemas for the serving module."""

import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import cast

import msgspec

from src.common.config import load_config

DEMO_FEATURES_PATH = Path(__file__).parent / "demo_features.json"

__all__ = [
    "BatchPredictionRequest",
    "BatchPredictionResponse",
    "ErrorResponse",
    "HealthResponse",
    "PredictionResponse",
    "get_demo_features",
    "get_pre_campaign_features",
    "get_target_classes",
]


@lru_cache
def get_demo_features() -> dict[str, float]:
    """Load demo features dict from demo_features.json."""
    with DEMO_FEATURES_PATH.open() as f:
        return cast(dict[str, float], json.load(f))


@lru_cache
def get_pre_campaign_features() -> tuple[str, ...]:
    """Load feature names from demo_features.json."""
    return tuple(get_demo_features().keys())


@lru_cache
def get_target_classes() -> dict[int, str]:
    """Load target class mappings from config."""
    return load_config().training.target_classes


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


class ErrorResponse(msgspec.Struct):
    """Error response schema."""

    error: str
    message: str
