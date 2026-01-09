"""Entry point for model training Cloud Run Job."""

import argparse
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from loguru import logger

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.common.schemas import ModelMetadata
from src.config import Settings
from src.data_sim import generate_data
from src.monitoring.drift import DataDriftDetector
from src.monitoring.reports import ReportGenerator
from src.training.config import CatBoostConfig, TrainingConfig
from src.training.data_loader import DataLoader
from src.training.evaluator import ModelEvaluator
from src.training.registry import ModelRegistry
from src.training.trainer import ModelTrainer


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train customer profitability prediction model"
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Model version (default: timestamp-based)",
    )
    parser.add_argument(
        "--use-local-data",
        action="store_true",
        help="Use local sample data instead of BigQuery",
    )
    parser.add_argument(
        "--local-data-path",
        type=str,
        default=None,
        help="Path to local CSV data file",
    )
    parser.add_argument(
        "--skip-registry",
        action="store_true",
        help="Skip model registration to GCS",
    )
    parser.add_argument(
        "--skip-drift-check",
        action="store_true",
        help="Skip data drift detection",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.55,
        help="Minimum accuracy threshold (default: 0.55)",
    )
    parser.add_argument(
        "--min-profit-lift",
        type=float,
        default=5.0,
        help="Minimum profit lift threshold (default: 5.0)",
    )
    parser.add_argument(
        "--mlflow-tracking",
        action="store_true",
        help="Enable MLflow tracking (local)",
    )

    return parser.parse_args()


def main() -> int:
    """
    Main entry point for training job.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_args()

    raw_data = load_training_data(bq_client, project_id, feature_table_id, target_table_id)
    preprocessed_data = preprocess_training_data(raw_data, categorical_features, drop_columns)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    # signature = infer_signature(preprocessed_data, target_data)   # may not be supported if logging model file as an artifact

    with mlflow.start_run() as parent_run:
        scores = k_fold_cross_validation(preprocessed_data, model_config)
        model = fit_model(preprocessed_data, model_config)
        # mlflow.catboost.log_model(model, "model", signature=signature)
        mlflow.log_params(model_config)
        mlflow.log_metrics(scores)
        # TODO: Also log plots?
        mlflow.log_artifacts(model)

        # TODO: This is used in model serving
        y_pred = final_model.predict(X_test,prediction_type='Class')

        mlflow.end_run()


if __name__ == "__main__":
    sys.exit(main())
