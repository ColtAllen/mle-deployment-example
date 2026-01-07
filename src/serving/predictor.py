"""Model prediction service."""

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from loguru import logger

from src.common.constants import (
    CATEGORICAL_FEATURES,
    PRE_CAMPAIGN_FEATURES,
    PROFIT_PAYOFFS,
    TARGET_CLASSES,
)
from src.common.exceptions import ModelNotFoundError, PredictionError
from src.common.schemas import ModelMetadata, PredictionRequest, PredictionResponse
from src.config import Settings
from src.training.registry import ModelRegistry


class ModelPredictor:
    """Service for loading models and making predictions."""

    def __init__(
        self,
        settings: Settings | None = None,
        model_version: str | None = None,
    ) -> None:
        """
        Initialize predictor.

        Args:
            settings: Application settings
            model_version: Specific model version to load (default: latest)
        """
        self.settings = settings or Settings()
        self.requested_version = model_version
        self._model: CatBoostClassifier | None = None
        self._metadata: ModelMetadata | None = None
        self._registry: ModelRegistry | None = None

    @property
    def registry(self) -> ModelRegistry:
        """Lazy-initialize model registry."""
        if self._registry is None:
            self._registry = ModelRegistry(settings=self.settings)
        return self._registry

    @property
    def model(self) -> CatBoostClassifier:
        """Get loaded model, loading if necessary."""
        if self._model is None:
            self.load_model()
        return self._model  # type: ignore

    @property
    def metadata(self) -> ModelMetadata | None:
        """Get model metadata."""
        return self._metadata

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    @property
    def version(self) -> str | None:
        """Get loaded model version."""
        return self._metadata.version if self._metadata else None

    def load_model(self, version: str | None = None) -> None:
        """
        Load model from registry.

        Args:
            version: Model version to load (default: latest or requested_version)
        """
        version = version or self.requested_version

        try:
            logger.info(f"Loading model version: {version or 'latest'}")

            # Get model path from registry
            model_path = self.registry.get_model_path(version)
            logger.info(f"Model path: {model_path}")

            # Download model to temp file
            with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as f:
                local_path = f.name

            actual_version = version or self.registry.get_latest_version()
            self.registry.download_model(actual_version, local_path)

            # Load model
            self._model = CatBoostClassifier()
            self._model.load_model(local_path)

            # Load metadata
            self._metadata = self.registry.get_metadata(actual_version)

            # Cleanup temp file
            Path(local_path).unlink(missing_ok=True)

            logger.info(f"Model loaded successfully: {self._metadata.version}")

        except ModelNotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise ModelNotFoundError(version or "latest") from e

    def load_model_from_path(self, path: str | Path) -> None:
        """
        Load model directly from file path.

        Useful for testing and local development.

        Args:
            path: Path to model file
        """
        logger.info(f"Loading model from path: {path}")
        self._model = CatBoostClassifier()
        self._model.load_model(str(path))

        # Create minimal metadata
        from datetime import datetime, timezone

        self._metadata = ModelMetadata(
            version="local",
            created_at=datetime.now(timezone.utc),
            accuracy=0.0,
            profit_lift=0.0,
            profitable_targeting_accuracy=0.0,
            training_rows=0,
            test_rows=0,
            model_path=str(path),
            metadata_path="",
        )

        logger.info("Local model loaded successfully")

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        """
        Make prediction for a single request.

        Args:
            request: Prediction request with 67 features

        Returns:
            PredictionResponse with prediction and probabilities
        """
        try:
            # Convert request to feature array
            features_dict = request.to_feature_dict()
            features_df = pd.DataFrame([features_dict])

            # Ensure correct column order
            features_df = features_df[PRE_CAMPAIGN_FEATURES]

            # Make prediction
            prediction = int(self.model.predict(features_df)[0])
            probabilities = self.model.predict_proba(features_df)[0]

            # Format probabilities
            proba_dict = {
                str(i): float(p) for i, p in enumerate(probabilities)
            }

            # Generate interpretation
            interpretation = self._generate_interpretation(prediction, probabilities)

            # Calculate expected profit
            expected_profit = self._calculate_expected_profit(probabilities)

            return PredictionResponse(
                prediction=prediction,
                probabilities=proba_dict,
                interpretation=interpretation,
                expected_profit=expected_profit,
                model_version=self.version or "unknown",
            )

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise PredictionError(str(e)) from e

    def predict_batch(
        self, requests: list[PredictionRequest]
    ) -> list[PredictionResponse]:
        """
        Make predictions for multiple requests.

        Args:
            requests: List of prediction requests

        Returns:
            List of prediction responses
        """
        return [self.predict(request) for request in requests]

    def predict_from_dict(self, features: dict[str, float]) -> PredictionResponse:
        """
        Make prediction from a feature dictionary.

        Args:
            features: Dict mapping feature names to values

        Returns:
            PredictionResponse
        """
        request = PredictionRequest(**features)
        return self.predict(request)

    def _generate_interpretation(
        self, prediction: int, probabilities: np.ndarray
    ) -> str:
        """Generate human-readable interpretation."""
        class_name = TARGET_CLASSES[prediction]
        confidence = probabilities[prediction] * 100

        if prediction == 0:
            return (
                f"Neither group is predicted to be profitable "
                f"({confidence:.1f}% confidence). Recommend not targeting."
            )
        else:
            return (
                f"{class_name.replace('_', ' ').title()} is predicted to be most profitable "
                f"({confidence:.1f}% confidence)."
            )

    def _calculate_expected_profit(self, probabilities: np.ndarray) -> float:
        """
        Calculate expected profit based on probability distribution.

        Assumes optimal decision-making based on probabilities.
        """
        # Probability of each class
        p_neither = probabilities[0]
        p_group1 = probabilities[1]
        p_group2 = probabilities[2]

        # Expected profit if we predict class 0 (don't target)
        ev_predict_0 = (
            p_neither * PROFIT_PAYOFFS["neither_skipped"]
            + p_group1 * PROFIT_PAYOFFS["neither_skipped"]
            + p_group2 * PROFIT_PAYOFFS["neither_skipped"]
        )

        # Expected profit if we predict class 1 (target group 1)
        ev_predict_1 = (
            p_neither * PROFIT_PAYOFFS["neither_targeted"]
            + p_group1 * PROFIT_PAYOFFS["correct_target"]
            + p_group2 * PROFIT_PAYOFFS["wrong_target"]
        )

        # Expected profit if we predict class 2 (target group 2)
        ev_predict_2 = (
            p_neither * PROFIT_PAYOFFS["neither_targeted"]
            + p_group1 * PROFIT_PAYOFFS["wrong_target"]
            + p_group2 * PROFIT_PAYOFFS["correct_target"]
        )

        # Return expected profit from optimal decision
        return max(ev_predict_0, ev_predict_1, ev_predict_2)

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance from loaded model."""
        if not self.is_loaded:
            raise PredictionError("Model not loaded")

        importance = self.model.get_feature_importance()
        return dict(zip(PRE_CAMPAIGN_FEATURES, importance))

    def health_check(self) -> dict[str, Any]:
        """
        Perform health check.

        Returns:
            Health status dict
        """
        return {
            "model_loaded": self.is_loaded,
            "model_version": self.version,
            "accuracy": self._metadata.accuracy if self._metadata else None,
            "profit_lift": self._metadata.profit_lift if self._metadata else None,
        }
