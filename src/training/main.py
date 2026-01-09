"""Entry point for model training Cloud Run Job."""

import argparse
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from google.cloud import aiplatform, bigquery
from loguru import logger
from sklearn.metrics import accuracy_score

from src.config import Settings, load_config
from src.training.train import (
    fit_model,
    k_fold_cross_validation,
    load_training_data,
    preprocess_training_data,
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train customer profitability prediction model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to config.json file (default: config.json)",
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
        help="Use local CSV files instead of BigQuery",
    )
    parser.add_argument(
        "--use-dbt",
        action="store_true",
        help="Use dbt-processed data from data/processed/",
    )
    parser.add_argument(
        "--local-data-path",
        type=str,
        default=None,
        help="Path to local CSV data file",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Override Vertex AI experiment name",
    )
    parser.add_argument(
        "--skip-drift-check",
        action="store_true",
        help="Skip data drift detection",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Minimum accuracy threshold (default: from config)",
    )
    parser.add_argument(
        "--min-profit-lift",
        type=float,
        default=None,
        help="Minimum profit lift threshold (default: from config)",
    )

    return parser.parse_args()


def calculate_profit_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate business profit metrics vs uniform random baseline."""
    payoffs = {
        "correct_target": 100,
        "wrong_target": -50,
        "neither_targeted": -100,
        "neither_skipped": 0,
    }

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    neither_mask = y_true == 0
    correct_mask = y_true == y_pred

    profit = np.where(
        neither_mask,
        np.where(y_pred == 0, payoffs["neither_skipped"], payoffs["neither_targeted"]),
        np.where(
            correct_mask,
            payoffs["correct_target"],
            np.where(y_pred == 0, payoffs["neither_skipped"], payoffs["wrong_target"]),
        ),
    )

    model_profit = profit.sum()

    # Baseline: uniform random (1/3 each class)
    baseline_per_sample = np.where(
        neither_mask,
        (1 / 3) * payoffs["neither_skipped"] + (2 / 3) * payoffs["neither_targeted"],
        (1 / 3) * payoffs["correct_target"]
        + (1 / 3) * payoffs["neither_skipped"]
        + (1 / 3) * payoffs["wrong_target"],
    )
    baseline_profit = baseline_per_sample.sum()

    profit_lift = model_profit / baseline_profit if baseline_profit != 0 else 0

    # Targeting accuracy on profitable campaigns only
    profitable_mask = y_true != 0
    targeting_accuracy = (
        (y_true[profitable_mask] == y_pred[profitable_mask]).mean()
        if profitable_mask.sum() > 0
        else 0.0
    )

    return {
        "model_profit": float(model_profit),
        "baseline_profit": float(baseline_profit),
        "profit_lift": float(profit_lift),
        "targeting_accuracy": float(targeting_accuracy),
    }


def main() -> int:
    """Main entry point for training job.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_args()

    # Load configuration
    settings = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    # Apply CLI overrides
    experiment_name = args.experiment_name or settings.vertex_ai.experiment_name
    min_accuracy = args.min_accuracy or settings.training.min_accuracy
    min_profit_lift = args.min_profit_lift or settings.training.min_profit_lift

    # Generate version if not provided
    version = args.version or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = f"training-{version}"

    logger.info(f"Starting training run: {run_name}")

    # Initialize Vertex AI
    aiplatform.init(
        project=settings.gcp.project_id,
        location=settings.gcp.region,
        experiment=experiment_name,
        staging_bucket=settings.vertex_ai.staging_bucket or None,
    )

    # Load data
    use_dbt = args.use_dbt or args.use_local_data
    bq_client = None if use_dbt else bigquery.Client(project=settings.gcp.project_id)

    features, target = load_training_data(
        bq_client=bq_client,
        project_id=settings.gcp.project_id,
        dataset_id=settings.gcp.dataset_id,
        feature_table_id=settings.gcp.feature_table_id,
        target_table_id=settings.gcp.target_table_id,
        use_dbt=use_dbt,
    )

    # Preprocess data
    pool = preprocess_training_data(
        features=features,
        target=target,
        categorical_features=settings.training.categorical_features,
    )

    # Get model config
    model_config = settings.catboost.to_dict()

    # Cross-validation
    logger.info("Running cross-validation...")
    _, avg_iterations = k_fold_cross_validation(
        pool=pool,
        model_config=model_config,
        fold_count=settings.training.cv_folds,
    )

    # Train final model
    logger.info("Training final model...")
    model = fit_model(
        pool=pool,
        model_config=model_config,
        iterations=avg_iterations,
    )

    # Evaluate
    y_pred = model.predict(pool).flatten().astype(int)
    accuracy = accuracy_score(target, y_pred)
    profit_metrics = calculate_profit_metrics(target.values, y_pred)

    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Profit lift: {profit_metrics['profit_lift']:.2f}")
    logger.info(f"Targeting accuracy: {profit_metrics['targeting_accuracy']:.4f}")

    # Check thresholds
    if accuracy < min_accuracy:
        logger.error(f"Accuracy {accuracy:.4f} below threshold {min_accuracy}")
        return 1

    if profit_metrics["profit_lift"] < min_profit_lift:
        logger.error(
            f"Profit lift {profit_metrics['profit_lift']:.2f} below threshold {min_profit_lift}"
        )
        return 1

    # Log to Vertex AI Experiments
    with aiplatform.start_run(run=run_name) as run:
        run.log_params(
            {
                "iterations": avg_iterations,
                "depth": model_config["depth"],
                "learning_rate": model_config["learning_rate"],
                "cv_folds": settings.training.cv_folds,
                "training_rows": len(features),
            }
        )

        run.log_metrics(
            {
                "accuracy": accuracy,
                "profit_lift": profit_metrics["profit_lift"],
                "targeting_accuracy": profit_metrics["targeting_accuracy"],
                "model_profit": profit_metrics["model_profit"],
            }
        )

        # Save model to temp file and log as artifact
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.cbm"
            model.save_model(str(model_path))

            # Log model artifact
            run.log_model(
                model=str(model_path),
                artifact_id="catboost-model",
            )

        logger.info(f"Model logged to Vertex AI experiment: {experiment_name}")

    logger.info(f"Training complete. Run: {run_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
