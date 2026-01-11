"""Custom exceptions for the prediction serving API."""

__all__ = ["ModelNotFoundError", "PredictionError"]


class ModelError(Exception):
    """Base exception for all pipeline errors."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class ModelNotFoundError(ModelError):
    """Raised when model is not available."""

    pass


class PredictionError(ModelError):
    """Raised when prediction fails."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(f"Prediction failed: {message}", details)
