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
from src.data_sim.generator import DataGenerator, GeneratorConfig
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

    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
    )

    logger.info("Starting model training job")

    # Generate version if not provided
    version = args.version
    if version is None:
        version = f"v{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    logger.info(f"Model version: {version}")

    try:
        settings = Settings()
        config = TrainingConfig(
            min_accuracy=args.min_accuracy,
            min_profit_lift=args.min_profit_lift,
        )

        # Initialize components
        data_loader = DataLoader(config, settings)
        trainer = ModelTrainer(config)
        evaluator = ModelEvaluator()
        report_generator = ReportGenerator()

        # Setup MLflow if enabled
        if args.mlflow_tracking:
            mlflow.set_tracking_uri(config.mlflow_tracking_uri)
            mlflow.set_experiment(config.mlflow_experiment_name)
            mlflow.start_run(run_name=version)
            logger.info("MLflow tracking enabled")

        # Load training data
        logger.info("Loading training data...")
        if args.use_local_data:
            if args.local_data_path:
                df = pd.read_csv(args.local_data_path)
            else:
                # Generate synthetic data for local testing
                logger.info("Generating synthetic data for local training...")
                generator = DataGenerator(
                    GeneratorConfig(n_samples=5000, random_seed=42)
                )
                df = generator.generate()

            X_train, X_test, y_train, y_test = data_loader.load_from_dataframe(df)
        else:
            X_train, X_test, y_train, y_test = data_loader.load_training_data()

        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")

        # Check for data drift
        if not args.skip_drift_check:
            logger.info("Checking for data drift...")
            drift_detector = DataDriftDetector()
            reference_data = data_loader.load_reference_data()

            if reference_data is not None:
                current_data = pd.concat([X_train, X_test])
                drift_result = drift_detector.detect_drift(
                    reference_data, current_data, generate_report=True
                )

                if drift_result.has_drift:
                    logger.warning(
                        f"Significant data drift detected: {drift_result.drift_share:.1%} "
                        f"of features drifted"
                    )

                # Save drift report
                if drift_result.report_html:
                    drift_report_path = report_generator.output_dir / f"drift_report_{version}.html"
                    drift_report_path.write_text(drift_result.report_html)
                    logger.info(f"Drift report saved to {drift_report_path}")

                if args.mlflow_tracking:
                    mlflow.log_metric("drift_share", drift_result.drift_share)
                    mlflow.log_metric("n_drifted_features", drift_result.n_drifted_features)
            else:
                logger.info("No reference data found, skipping drift check")

        # Train model
        logger.info("Training model...")
        model = trainer.train(X_train, y_train, X_test, y_test)

        # Evaluate model
        logger.info("Evaluating model...")
        y_pred = trainer.predict(X_test)
        y_proba = trainer.predict_proba(X_test)

        metrics = evaluator.evaluate(y_test, y_pred, y_proba)

        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Profit Lift: {metrics['profit_lift']:.2f}x")
        logger.info(f"Targeting Accuracy: {metrics['targeting_accuracy']:.2%}")

        # Log metrics to MLflow
        if args.mlflow_tracking:
            mlflow.log_metrics({
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "total_profit": metrics["total_profit"],
                "profit_lift": metrics["profit_lift"],
                "targeting_accuracy": metrics["targeting_accuracy"],
            })
            mlflow.log_params(config.catboost.to_dict())

        # Check minimum thresholds
        if metrics["accuracy"] < config.min_accuracy:
            logger.error(
                f"Model accuracy {metrics['accuracy']:.4f} below minimum threshold "
                f"{config.min_accuracy}"
            )
            return 1

        if metrics["profit_lift"] < config.min_profit_lift:
            logger.error(
                f"Model profit lift {metrics['profit_lift']:.2f}x below minimum threshold "
                f"{config.min_profit_lift}"
            )
            return 1

        # Generate performance report
        logger.info("Generating performance report...")
        perf_report_path = report_generator.generate_performance_report(metrics, version)

        # Save model
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.cbm"
            trainer.save_model(model_path)

            if args.mlflow_tracking:
                mlflow.log_artifact(str(model_path))
                mlflow.log_artifact(perf_report_path)

            # Register model to GCS
            if not args.skip_registry:
                logger.info("Registering model to GCS...")
                registry = ModelRegistry(settings=settings)

                metadata = ModelMetadata(
                    version=version,
                    created_at=datetime.now(timezone.utc),
                    accuracy=metrics["accuracy"],
                    profit_lift=metrics["profit_lift"],
                    profitable_targeting_accuracy=metrics["targeting_accuracy"],
                    training_rows=len(X_train),
                    test_rows=len(X_test),
                    model_path=f"gs://{registry.bucket_name}/models/{version}/model.cbm",
                    metadata_path=f"gs://{registry.bucket_name}/models/{version}/metadata.json",
                )

                reports = {
                    "performance_report.html": perf_report_path,
                }

                registry.register_model(model_path, metadata, reports)

                # Save reference data for future drift detection
                logger.info("Saving reference data...")
                reference_df = pd.concat([X_train, X_test])
                data_loader.save_reference_data(reference_df)

        if args.mlflow_tracking:
            mlflow.end_run()

        logger.info("Training job completed successfully")
        return 0

    except Exception as e:
        logger.exception(f"Training job failed: {e}")
        if args.mlflow_tracking:
            mlflow.end_run(status="FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
