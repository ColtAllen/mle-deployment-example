"""Custom exceptions for the ML pipeline."""


class PipelineError(Exception):
    """Base exception for all pipeline errors."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class ModelNotFoundError(PipelineError):
    """Raised when a model cannot be found in the registry."""

    def __init__(self, version: str, details: dict | None = None) -> None:
        message = f"Model version '{version}' not found in registry"
        super().__init__(message, details)
        self.version = version


class PredictionError(PipelineError):
    """Raised when prediction fails."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(f"Prediction failed: {message}", details)
