"""Custom exceptions for the prediction serving API."""

__all__ = ["PredictionError"]


class PredictionError(Exception):
    """Raised when prediction fails."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Prediction failed: {message}")
