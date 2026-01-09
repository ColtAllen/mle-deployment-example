"""msgspec schemas for the serving module."""

import msgspec

from src.serving.constants import PRE_CAMPAIGN_FEATURES


class PredictionRequest(msgspec.Struct):
    """Request schema for prediction endpoint.

    Uses a features dict for simplicity instead of 67 individual fields.
    """

    features: dict[str, float]

    def __post_init__(self) -> None:
        """Validate required features are present."""
        missing = set(PRE_CAMPAIGN_FEATURES) - set(self.features.keys())
        if missing:
            raise ValueError(f"Missing required features: {sorted(missing)}")
        extra = set(self.features.keys()) - set(PRE_CAMPAIGN_FEATURES)
        if extra:
            raise ValueError(f"Unknown features: {sorted(extra)}")


class PredictionResponse(msgspec.Struct):
    """Minimal prediction response."""

    prediction: int
    # TODO: consider adding these
    # interpretation: str
    # model_version: str
    # timestamp: datetime = msgspec.field(default_factory=datetime.utcnow)
    # input_sample: dict[str, float]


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
