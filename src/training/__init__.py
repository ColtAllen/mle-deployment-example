"""Training module for customer profitability prediction model."""

from typing import Any

from src.training.config import CatBoostConfig, TrainingConfig

__all__ = [
    "CatBoostConfig",
    "TrainingConfig",
]


def __getattr__(name: str) -> Any:
    """Lazy import heavy modules to avoid circular imports."""
    if name in (
        "fit_model",
        "k_fold_cross_validation",
        "load_training_data",
        "preprocess_training_data",
    ):
        from src.training import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
