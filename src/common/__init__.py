"""Common utilities, schemas, and constants for the ML pipeline."""

from src.common.constants import (
    CATEGORICAL_FEATURES,
    PRE_CAMPAIGN_FEATURES,
    POST_CAMPAIGN_FEATURES,
    ALL_FEATURES,
    TARGET_CLASSES,
    PROFIT_PAYOFFS,
)
from src.common.exceptions import (
    ModelNotFoundError,
    PredictionError,
    DataValidationError,
    RegistryError,
)
from src.common.schemas import (
    PredictionRequest,
    PredictionResponse,
    DemoPredictionResponse,
    ModelMetadata,
    HealthResponse,
)

__all__ = [
    # Constants
    "CATEGORICAL_FEATURES",
    "PRE_CAMPAIGN_FEATURES",
    "POST_CAMPAIGN_FEATURES",
    "ALL_FEATURES",
    "TARGET_CLASSES",
    "PROFIT_PAYOFFS",
    # Exceptions
    "ModelNotFoundError",
    "PredictionError",
    "DataValidationError",
    "RegistryError",
    # Schemas
    "PredictionRequest",
    "PredictionResponse",
    "DemoPredictionResponse",
    "ModelMetadata",
    "HealthResponse",
]
