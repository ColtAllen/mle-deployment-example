"""Model evaluation with business metrics."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.common.constants import PROFIT_PAYOFFS, TARGET_CLASSES


@dataclass
class ProfitMetrics:
    """Business-oriented profit metrics."""

    total_profit: float
    profit_per_prediction: float
    profit_lift: float  # vs random baseline
    value_capture_rate: float
    targeting_accuracy: float  # Accuracy on profitable campaigns only


class ModelEvaluator:
    """Evaluate model with ML and business metrics."""

    def __init__(self, payoffs: dict[str, int] | None = None) -> None:
        """Initialize evaluator with profit payoffs."""
        self.payoffs = payoffs or PROFIT_PAYOFFS

    def evaluate(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray,
        y_proba: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Comprehensive model evaluation.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Optional probability predictions

        Returns:
            Dict containing all metrics
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # ML metrics
        ml_metrics = self._compute_ml_metrics(y_true, y_pred)

        # Business metrics
        profit_metrics = self._compute_profit_metrics(y_true, y_pred)

        # Combine all metrics
        metrics = {
            **ml_metrics,
            "total_profit": profit_metrics.total_profit,
            "profit_per_prediction": profit_metrics.profit_per_prediction,
            "profit_lift": profit_metrics.profit_lift,
            "value_capture_rate": profit_metrics.value_capture_rate,
            "targeting_accuracy": profit_metrics.targeting_accuracy,
        }

        logger.info(f"Evaluation metrics: accuracy={metrics['accuracy']:.4f}, "
                   f"profit_lift={metrics['profit_lift']:.2f}x")

        return metrics

    def _compute_ml_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, Any]:
        """Compute standard ML metrics."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(
                y_true, y_pred, target_names=TARGET_CLASSES, output_dict=True
            ),
        }

    def _compute_profit_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> ProfitMetrics:
        """Compute business profit metrics."""
        n_samples = len(y_true)

        # Calculate actual profit from predictions
        total_profit = 0.0
        correct_targeting = 0
        profitable_campaigns = 0  # Campaigns where target is 1 or 2

        for true, pred in zip(y_true, y_pred):
            if true == 0:  # Neither group is profitable
                if pred == 0:
                    # Correctly predicted neither - no action taken
                    profit = self.payoffs["neither_skipped"]
                else:
                    # Targeted a group when neither was profitable
                    profit = self.payoffs["neither_targeted"]
            else:  # Group 1 or 2 is profitable
                profitable_campaigns += 1
                if pred == true:
                    # Correctly identified profitable group
                    profit = self.payoffs["correct_target"]
                    correct_targeting += 1
                elif pred == 0:
                    # Predicted neither but there was a profitable group
                    profit = self.payoffs["neither_skipped"]
                else:
                    # Targeted wrong group
                    profit = self.payoffs["wrong_target"]

            total_profit += profit

        # Calculate baseline (random) profit for comparison
        baseline_profit = self._calculate_baseline_profit(y_true)

        # Calculate lift
        profit_lift = (
            total_profit / baseline_profit if baseline_profit != 0 else 0.0
        )

        # Calculate targeting accuracy (only on profitable campaigns)
        targeting_accuracy = (
            correct_targeting / profitable_campaigns
            if profitable_campaigns > 0
            else 0.0
        )

        # Calculate maximum possible profit
        max_profit = self._calculate_max_profit(y_true)
        value_capture_rate = total_profit / max_profit if max_profit > 0 else 0.0

        return ProfitMetrics(
            total_profit=total_profit,
            profit_per_prediction=total_profit / n_samples,
            profit_lift=profit_lift,
            value_capture_rate=value_capture_rate,
            targeting_accuracy=targeting_accuracy,
        )

    def _calculate_baseline_profit(self, y_true: np.ndarray) -> float:
        """Calculate expected profit from random predictions."""
        n_samples = len(y_true)

        # Random strategy: predict each class with equal probability
        expected_profit = 0.0
        for true in y_true:
            if true == 0:
                # P(correct) = 1/3, P(wrong) = 2/3
                expected_profit += (
                    (1 / 3) * self.payoffs["neither_skipped"]
                    + (2 / 3) * self.payoffs["neither_targeted"]
                )
            else:
                # P(correct) = 1/3, P(neither) = 1/3, P(wrong_target) = 1/3
                expected_profit += (
                    (1 / 3) * self.payoffs["correct_target"]
                    + (1 / 3) * self.payoffs["neither_skipped"]
                    + (1 / 3) * self.payoffs["wrong_target"]
                )

        return expected_profit

    def _calculate_max_profit(self, y_true: np.ndarray) -> float:
        """Calculate maximum possible profit with perfect predictions."""
        max_profit = 0.0
        for true in y_true:
            if true == 0:
                max_profit += self.payoffs["neither_skipped"]
            else:
                max_profit += self.payoffs["correct_target"]
        return max_profit

    def compare_models(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred_new: np.ndarray,
        y_pred_current: np.ndarray,
    ) -> dict[str, Any]:
        """
        Compare new model against current model.

        Args:
            y_true: True labels
            y_pred_new: Predictions from new model
            y_pred_current: Predictions from current model

        Returns:
            Comparison metrics
        """
        new_metrics = self.evaluate(y_true, y_pred_new)
        current_metrics = self.evaluate(y_true, y_pred_current)

        comparison = {
            "new_model": new_metrics,
            "current_model": current_metrics,
            "accuracy_improvement": new_metrics["accuracy"] - current_metrics["accuracy"],
            "profit_improvement": new_metrics["total_profit"] - current_metrics["total_profit"],
            "profit_lift_improvement": new_metrics["profit_lift"] - current_metrics["profit_lift"],
            "is_better": (
                new_metrics["accuracy"] >= current_metrics["accuracy"]
                and new_metrics["profit_lift"] >= current_metrics["profit_lift"]
            ),
        }

        return comparison

    def generate_report(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray,
        model_version: str,
    ) -> str:
        """
        Generate text evaluation report.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_version: Model version string

        Returns:
            Formatted report string
        """
        metrics = self.evaluate(y_true, y_pred)

        report = f"""
Model Evaluation Report
=======================
Model Version: {model_version}

ML Metrics
----------
Accuracy: {metrics['accuracy']:.4f}
Precision (macro): {metrics['precision_macro']:.4f}
Recall (macro): {metrics['recall_macro']:.4f}
F1 Score (macro): {metrics['f1_macro']:.4f}

Business Metrics
----------------
Total Profit: ${metrics['total_profit']:,.2f}
Profit per Prediction: ${metrics['profit_per_prediction']:.2f}
Profit Lift vs Random: {metrics['profit_lift']:.2f}x
Value Capture Rate: {metrics['value_capture_rate']:.2%}
Targeting Accuracy: {metrics['targeting_accuracy']:.2%}

Confusion Matrix
----------------
{np.array(metrics['confusion_matrix'])}

Classification Report
---------------------
{classification_report(y_true, y_pred, target_names=TARGET_CLASSES)}
"""
        return report
