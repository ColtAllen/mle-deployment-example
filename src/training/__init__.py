"""Training module for customer profitability prediction model."""

from src.training.config_train import CatBoostConfig, TrainingConfig
from src.training.train import (
    # SHAP_AVAILABLE,
    calculate_profit_metrics,
    extract_model_metrics,
    extract_model_params,
    fit_model,
    gcs_upload,
    kfold_cv,
    load_training_data,
    preprocess_training_data,
    shap_plot,
    write_model_uri,
)

__all__ = [
    # "SHAP_AVAILABLE",
    "CatBoostConfig",
    "TrainingConfig",
    "calculate_profit_metrics",
    "extract_model_metrics",
    "extract_model_params",
    "fit_model",
    "gcs_upload",
    "kfold_cv",
    "load_training_data",
    "preprocess_training_data",
    "shap_plot",
    "write_model_uri",
]
