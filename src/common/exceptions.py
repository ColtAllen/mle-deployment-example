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


class DataValidationError(PipelineError):
    """Raised when data validation fails."""

    def __init__(
        self,
        message: str,
        invalid_fields: list[str] | None = None,
        details: dict | None = None,
    ) -> None:
        super().__init__(f"Data validation failed: {message}", details)
        self.invalid_fields = invalid_fields or []


class RegistryError(PipelineError):
    """Raised when model registry operations fail."""

    def __init__(self, operation: str, message: str, details: dict | None = None) -> None:
        super().__init__(f"Registry {operation} failed: {message}", details)
        self.operation = operation


class TrainingError(PipelineError):
    """Raised when model training fails."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(f"Training failed: {message}", details)


class DriftDetectionError(PipelineError):
    """Raised when drift detection fails."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(f"Drift detection failed: {message}", details)


class ConfigurationError(PipelineError):
    """Raised when configuration is invalid or missing."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(f"Configuration error: {message}", details)
