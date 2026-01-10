"""Entry point for model training Cloud Run Job."""

import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from google.cloud import aiplatform, bigquery
from loguru import logger
from sklearn.metrics import accuracy_score

from src.training.cli import parse_args
from src.training.train import (
    fit_model,
    k_fold_cross_validation,
    load_training_data,
    preprocess_training_data,
)


# TODO: move into train.py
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


# TODO: config needs to be a parameter and passed in here
def main() -> int:
    """Main entry point for training job.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    settings, args = parse_args()
    logger.info(f"Loaded config from {args.config}")

    # Apply CLI overrides
    experiment_name = args.experiment_name or settings.vertex_ai.experiment_name
    min_accuracy = float(args.min_accuracy) if args.min_accuracy else settings.training.min_accuracy
    min_profit_lift = (
        float(args.min_profit_lift) if args.min_profit_lift else settings.training.min_profit_lift
    )

    # Generate version if not provided
    version = args.version or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_name = f"training-{version}"

    logger.info(f"Starting training run: {run_name}")

    # Initialize Vertex AI
    aiplatform.init(
        project=settings.gcp.project_id,
        location=settings.gcp.region,
        experiment=experiment_name,
        experiment_description=settings.vertex_ai.experiment_description,
        staging_bucket=settings.vertex_ai.staging_bucket,
    )

    # Load data from BigQuery
    bq_client = bigquery.Client(project=settings.gcp.project_id)

    features, target = load_training_data(
        bq_client=bq_client,
        project_id=settings.gcp.project_id,
        dataset_id=settings.gcp.dataset_id,
        feature_table_id=settings.gcp.feature_table_id,
        target_table_id=settings.gcp.target_table_id,
    )

    # Preprocess data
    pool = preprocess_training_data(
        features=features,
        target=target,
        categorical_features=settings.training.categorical_features,
        drop_columns=settings.training.drop_columns,
    )

    # Get model config
    model_config = settings.catboost.to_dict()

    # Cross-validation
    logger.info("Running cross-validation...")
    _, avg_iterations = k_fold_cross_validation(
        pool=pool,
        model_config=model_config,
        k_folds_cv=settings.training.k_folds_cv,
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
    profit_metrics = calculate_profit_metrics(target.to_numpy(), y_pred)

    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Profit lift: {profit_metrics['profit_lift']:.2f}")
    logger.info(f"Targeting accuracy: {profit_metrics['targeting_accuracy']:.4f}")

    # TODO: Log these business metrics, but do not let them break the pipeline
    # # Check thresholds
    # if accuracy < min_accuracy:
    #     logger.error(f"Accuracy {accuracy:.4f} below threshold {min_accuracy}")
    #     return 1

    # if profit_metrics["profit_lift"] < min_profit_lift:
    #     logger.error(
    #         f"Profit lift {profit_metrics['profit_lift']:.2f} below threshold {min_profit_lift}"
    #     )
    #     return 1

    # TODO: Log Vertex AI confusion matrix, and SHAP feature importance bar plots
    # Log to Vertex AI Experiments
    with aiplatform.start_run(run=run_name) as run:
        params = model.get_all_params()
        params["training_rows"] = len(features)
        run.log_params(params)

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

            # TODO: also log confusion matrix and SHAP feature importance plot
            # TODO: do artifacts need to be created for loggings? Is the Execution class needed for this?

        logger.info(f"Model logged to Vertex AI experiment: {experiment_name}")

    logger.info(f"Training complete. Run: {run_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
