"""Entry point for model training Cloud Run Job."""

import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from google.cloud import aiplatform, storage
from loguru import logger

from src.common.cli_utils import apply_settings_overrides
from src.common.config import load_config
from src.data_etl import BigQueryClient
from src.training.cli_train import parse_args
from src.training.train import (
    SHAP_AVAILABLE,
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

__all__ = ["main"]


def main() -> int:
    """Entry point for model training pipeline.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_args()
    settings = load_config(args.config)
    settings = apply_settings_overrides(settings, args)

    run_time = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_name = f"training-{run_time}"

    logger.info(f"Starting training run: {run_name}")

    # Initialize clients
    aiplatform.init(
        project=settings.gcp.project_id,
        location=settings.gcp.region,
        experiment=settings.vertex_ai.experiment_name,
        experiment_description=settings.vertex_ai.experiment_description,
        staging_bucket=settings.vertex_ai.staging_bucket,
    )

    gcs_client = storage.Client(project=settings.gcp.project_id)
    bq_client = BigQueryClient(
        project_id=settings.gcp.project_id,
        dataset_id=settings.gcp.dataset_id,
    )

    # Load and preprocess data
    features, target = load_training_data(
        bq_client=bq_client,
        feature_table_id=settings.gcp.feature_table_id,
        target_table_id=settings.gcp.target_table_id,
        target_column="target",
    )

    pool = preprocess_training_data(
        features=features,
        target=target,
        categorical_features=settings.training.categorical_features,
        drop_columns=settings.training.drop_columns,
    )

    model_config = settings.catboost.to_dict()

    # Cross-validation (return type is now just int)
    logger.info("Running cross-validation...")
    avg_iterations = kfold_cv(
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

    # Generate predictions and metrics
    y_pred = model.predict(pool).flatten().astype(int)
    y_true = target.to_numpy()

    profit_metrics = calculate_profit_metrics(
        y_true=y_true,
        y_pred=y_pred,
        metric_payoff=settings.training.metric_payoff,
    )

    all_metrics, confusion_matrix_list = extract_model_metrics(
        y_true=y_true,
        y_pred=y_pred,
        profit_metrics=profit_metrics,
        classification_avg=settings.training.classification_avg,
        confusion_normalize=settings.training.confusion_normalize,
    )

    params, labels = extract_model_params(
        model=model,
        exclude_params=settings.training.exclude_params,
    )
    params["training_rows"] = len(features)

    # Log metrics
    logger.info(f"Accuracy: {all_metrics['accuracy']:.4f}")
    logger.info(f"Profit lift: {all_metrics['profit_lift']:.2f}")
    logger.info(f"Targeting accuracy: {all_metrics['targeting_accuracy']:.4f}")

    # Log threshold warnings (non-blocking)
    if all_metrics["accuracy"] < settings.training.min_accuracy:
        logger.warning(
            f"Accuracy {all_metrics['accuracy']:.4f} below threshold "
            f"{settings.training.min_accuracy}"
        )
    if all_metrics["profit_lift"] < settings.training.min_profit_lift:
        logger.warning(
            f"Profit lift {all_metrics['profit_lift']:.2f} below threshold "
            f"{settings.training.min_profit_lift}"
        )

    # Vertex AI logging with execution context
    with aiplatform.start_run(run=run_name) as run:
        run.log_params(params)
        run.log_metrics(all_metrics)
        run.log_classification_metrics(
            display_name="confusion-matrix",
            labels=labels,
            matrix=confusion_matrix_list,
        )

        # Create execution context for artifact logging
        with aiplatform.start_execution(
            schema_title="system.ContainerExecution",
            display_name=f"training-execution-{run_time}",
        ) as execution:
            artifacts = []

            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir)

                # Save and upload model
                model_path = tmpdir_path / "model.cbm"
                model.save_model(str(model_path))

                model_uri = gcs_upload(
                    client=gcs_client,
                    bucket_name=settings.vertex_ai.staging_bucket,
                    gcs_path=settings.vertex_ai.model_gcs_path,
                    local_file_path=str(model_path),
                    run_time=run_time,
                )

                # Create model artifact
                model_artifact = aiplatform.Artifact.create(
                    schema_title="system.Model",
                    display_name=f"catboost-model-{run_time}",
                    description="Trained CatBoost model for customer profitability prediction",
                    uri=model_uri,
                    resource_id=f"catboost-model-{run_time}",
                )
                artifacts.append(model_artifact)

                # Write model URI for serving discovery
                write_model_uri(
                    client=gcs_client,
                    bucket_name=settings.vertex_ai.staging_bucket,
                    uri_path=settings.vertex_ai.model_uri_path,
                    model_uri=model_uri,
                )

                # Generate and upload SHAP plot if enabled and available
                if settings.training.generate_shap_plot and SHAP_AVAILABLE:
                    logger.info("Generating SHAP feature importance plot...")

                    # Get feature data as DataFrame for SHAP
                    feature_data = pool.get_features()
                    feature_cols = [
                        c for c in features.columns if c not in settings.training.drop_columns
                    ]
                    feature_df = pd.DataFrame(feature_data, columns=feature_cols)

                    fig = shap_plot(
                        model=model,
                        features=feature_df,
                        n_bars=settings.training.shap_n_bars,
                    )

                    shap_path = tmpdir_path / "shap_chart.png"
                    fig.savefig(shap_path, bbox_inches="tight", dpi=150)
                    plt.close(fig)

                    shap_uri = gcs_upload(
                        client=gcs_client,
                        bucket_name=settings.vertex_ai.staging_bucket,
                        gcs_path=settings.vertex_ai.plots_gcs_path,
                        local_file_path=str(shap_path),
                        run_time=run_time,
                    )

                    # Create SHAP artifact
                    shap_artifact = aiplatform.Artifact.create(
                        schema_title="system.Artifact",
                        display_name=f"shap-importance-{run_time}",
                        description="SHAP feature importance bar plot",
                        uri=shap_uri,
                        resource_id=f"shap-chart-{run_time}",
                    )
                    artifacts.append(shap_artifact)
                elif settings.training.generate_shap_plot and not SHAP_AVAILABLE:
                    logger.warning(
                        "SHAP plot generation skipped: shap not available "
                        "(numba incompatible with Python 3.13+)"
                    )

            # Assign all artifacts to execution
            execution.assign_output_artifacts(artifacts)

        logger.info(
            f"Model and artifacts logged to Vertex AI experiment: "
            f"{settings.vertex_ai.experiment_name}"
        )

    logger.info(f"Training complete. Run: {run_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
