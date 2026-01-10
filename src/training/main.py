"""Entry point for model training Cloud Run Job."""

import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import shap
from google.cloud import aiplatform
from loguru import logger
from sklearn.metrics import accuracy_score, confusion_matrix

from src.common.cli_utils import apply_settings_overrides
from src.common.config import Settings, load_config
from src.data_etl.bigquery import BigQueryClient
from src.training.cli_train import parse_args
from src.training.train import (
    calculate_profit_metrics,
    fit_model,
    k_fold_cross_validation,
    load_training_data,
    preprocess_training_data,
)

__all__ = ["main"]


def main(*, settings: Settings | None = None, run_name: str | None = None) -> int:
    """Main entry point for training job.

    Args:
        settings: Optional Settings instance (loads from config if None)
        run_name: Name for this training run (auto-generated if None)

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    if settings is None:
        args = parse_args()
        settings = load_config(args.config)
        settings = apply_settings_overrides(settings, args)
    if run_name is None:
        run_name = f"training-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"

    logger.info(f"Starting training run: {run_name}")

    # Initialize Vertex AI
    aiplatform.init(
        project=settings.gcp.project_id,
        location=settings.gcp.region,
        experiment=settings.vertex_ai.experiment_name,
        experiment_description=settings.vertex_ai.experiment_description,
        staging_bucket=settings.vertex_ai.staging_bucket,
    )

    # Load data from BigQuery
    bq_client = BigQueryClient(
        project_id=settings.gcp.project_id,
        dataset_id=settings.gcp.dataset_id,
    )

    features, target = load_training_data(
        bq_client=bq_client,
        feature_table_id=settings.gcp.feature_table_id,
        target_table_id=settings.gcp.target_table_id,
        target_column="target",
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
    profit_metrics = calculate_profit_metrics(
        y_true=target.to_numpy(),
        y_pred=y_pred,
    )

    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Profit lift: {profit_metrics['profit_lift']:.2f}")
    logger.info(f"Targeting accuracy: {profit_metrics['targeting_accuracy']:.4f}")

    # Log threshold warnings (non-blocking)
    if accuracy < settings.training.min_accuracy:
        logger.warning(f"Accuracy {accuracy:.4f} below threshold {settings.training.min_accuracy}")
    if profit_metrics["profit_lift"] < settings.training.min_profit_lift:
        logger.warning(
            f"Profit lift {profit_metrics['profit_lift']:.2f} below threshold "
            f"{settings.training.min_profit_lift}"
        )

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

        # Save artifacts to temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Save and log model
            model_path = tmpdir_path / "model.cbm"
            model.save_model(str(model_path))
            run.log_model(
                model=str(model_path),
                artifact_id="catboost-model",
            )

            # Log confusion matrix
            cm = confusion_matrix(target, y_pred)
            run.log_classification_metrics(
                labels=["neither", "group_1", "group_2"],
                matrix=cm.tolist(),
                display_name="Confusion Matrix",
            )

            # Generate and log SHAP feature importance plot
            logger.info("Generating SHAP feature importance...")
            feature_data = pool.get_features()
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(feature_data)

            plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values,
                feature_data,
                show=False,
                plot_type="bar",
            )
            shap_path = tmpdir_path / "shap_importance.png"
            plt.savefig(shap_path, bbox_inches="tight", dpi=150)
            plt.close()

            # Log SHAP plot as artifact
            run.log_artifact(
                artifact_path=str(shap_path),
                artifact_id="shap-importance",
            )

        logger.info(
            f"Model and artifacts logged to Vertex AI experiment: "
            f"{settings.vertex_ai.experiment_name}"
        )

    logger.info(f"Training complete. Run: {run_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
