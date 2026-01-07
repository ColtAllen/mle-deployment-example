"""CatBoost model trainer."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from loguru import logger

from src.common.constants import CATEGORICAL_FEATURES, PRE_CAMPAIGN_FEATURES
from src.training.config import CatBoostConfig, TrainingConfig


class ModelTrainer:
    """Train CatBoost classification model."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        """Initialize trainer with configuration."""
        self.config = config or TrainingConfig()
        self.model: CatBoostClassifier | None = None
        self._feature_importance: pd.DataFrame | None = None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> CatBoostClassifier:
        """
        Train the CatBoost model.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Optional validation features for early stopping
            y_val: Optional validation targets for early stopping

        Returns:
            Trained CatBoostClassifier
        """
        logger.info("Initializing CatBoost classifier")
        logger.info(f"Training config: {self.config.catboost}")

        # Initialize model
        self.model = CatBoostClassifier(**self.config.catboost.to_dict())

        # Get categorical feature indices
        cat_indices = self._get_categorical_indices(X_train.columns.tolist())

        # Create training pool
        train_pool = Pool(
            data=X_train,
            label=y_train,
            cat_features=cat_indices,
        )

        # Create validation pool if provided
        eval_pool = None
        if X_val is not None and y_val is not None:
            eval_pool = Pool(
                data=X_val,
                label=y_val,
                cat_features=cat_indices,
            )

        # Train model
        logger.info(f"Training on {len(X_train)} samples")
        self.model.fit(
            train_pool,
            eval_set=eval_pool,
            use_best_model=eval_pool is not None,
        )

        # Store feature importance
        self._compute_feature_importance(X_train.columns.tolist())

        logger.info("Training complete")
        return self.model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions.

        Args:
            X: Features for prediction

        Returns:
            Array of predicted class labels
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        return self.model.predict(X).flatten()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate probability predictions.

        Args:
            X: Features for prediction

        Returns:
            Array of shape (n_samples, n_classes) with class probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        return self.model.predict_proba(X)

    def save_model(self, path: str | Path) -> str:
        """
        Save model to file.

        Args:
            path: Path to save model file

        Returns:
            Path where model was saved
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.model.save_model(str(path))
        logger.info(f"Model saved to {path}")
        return str(path)

    def load_model(self, path: str | Path) -> CatBoostClassifier:
        """
        Load model from file.

        Args:
            path: Path to model file

        Returns:
            Loaded CatBoostClassifier
        """
        self.model = CatBoostClassifier()
        self.model.load_model(str(path))
        logger.info(f"Model loaded from {path}")
        return self.model

    @property
    def feature_importance(self) -> pd.DataFrame:
        """Get feature importance as DataFrame."""
        if self._feature_importance is None:
            raise ValueError("Model not trained. Call train() first.")
        return self._feature_importance

    def _get_categorical_indices(self, columns: list[str]) -> list[int]:
        """Get indices of categorical features."""
        indices = []
        for cat_feature in CATEGORICAL_FEATURES:
            if cat_feature in columns:
                indices.append(columns.index(cat_feature))
        return indices

    def _compute_feature_importance(self, columns: list[str]) -> None:
        """Compute and store feature importance."""
        if self.model is None:
            return

        importance = self.model.get_feature_importance()
        self._feature_importance = pd.DataFrame(
            {"feature": columns, "importance": importance}
        ).sort_values("importance", ascending=False)

    def get_best_iteration(self) -> int | None:
        """Get best iteration from early stopping."""
        if self.model is None:
            return None
        return self.model.get_best_iteration()

    def get_model_params(self) -> dict[str, Any]:
        """Get all model parameters."""
        if self.model is None:
            return {}
        return self.model.get_all_params()

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_folds: int = 5,
    ) -> dict[str, list[float]]:
        """
        Perform cross-validation.

        Args:
            X: Features
            y: Targets
            n_folds: Number of CV folds

        Returns:
            Dict with train and test metrics per fold
        """
        from catboost import cv

        cat_indices = self._get_categorical_indices(X.columns.tolist())

        pool = Pool(
            data=X,
            label=y,
            cat_features=cat_indices,
        )

        cv_results = cv(
            pool=pool,
            params=self.config.catboost.to_dict(),
            fold_count=n_folds,
            shuffle=True,
            partition_random_seed=self.config.catboost.random_seed,
            verbose=False,
        )

        return {
            "train_accuracy": cv_results["train-Accuracy-mean"].tolist(),
            "test_accuracy": cv_results["test-Accuracy-mean"].tolist(),
        }
