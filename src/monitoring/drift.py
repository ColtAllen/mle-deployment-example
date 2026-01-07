"""Data drift detection using EvidentlyAI."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from loguru import logger

from src.common.constants import CATEGORICAL_FEATURES, PRE_CAMPAIGN_FEATURES


@dataclass
class DriftConfig:
    """Configuration for drift detection."""

    # Drift thresholds
    dataset_drift_threshold: float = 0.50  # % of features with drift
    column_drift_threshold: float = 0.10  # p-value threshold

    # Statistical test configuration
    stattest: str = "ks"  # Kolmogorov-Smirnov for continuous
    stattest_threshold: float = 0.05
    cat_stattest: str = "chisquare"  # Chi-square for categorical
    cat_stattest_threshold: float = 0.05


@dataclass
class DriftResult:
    """Results from drift detection."""

    has_drift: bool
    drift_share: float  # % of features with drift
    n_drifted_features: int
    drifted_features: list[str]
    feature_drift_scores: dict[str, float]
    report_html: str | None = None


class DataDriftDetector:
    """Detect data drift between reference and current datasets."""

    def __init__(self, config: DriftConfig | None = None) -> None:
        """Initialize detector with configuration."""
        self.config = config or DriftConfig()
        self._column_mapping = self._create_column_mapping()

    def detect_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        generate_report: bool = True,
    ) -> DriftResult:
        """
        Detect data drift between reference and current datasets.

        Args:
            reference_data: Reference (training) dataset
            current_data: Current (production/new) dataset
            generate_report: Whether to generate HTML report

        Returns:
            DriftResult with drift analysis
        """
        logger.info(
            f"Checking drift: reference={len(reference_data)} rows, "
            f"current={len(current_data)} rows"
        )

        # Ensure both datasets have required features
        reference_data = reference_data[PRE_CAMPAIGN_FEATURES].copy()
        current_data = current_data[PRE_CAMPAIGN_FEATURES].copy()

        # Create drift report
        report = Report(metrics=[DataDriftPreset()])

        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self._column_mapping,
        )

        # Extract results
        result_dict = report.as_dict()
        drift_metrics = self._extract_drift_metrics(result_dict)

        # Determine if drift is significant
        has_drift = drift_metrics["drift_share"] > self.config.dataset_drift_threshold

        result = DriftResult(
            has_drift=has_drift,
            drift_share=drift_metrics["drift_share"],
            n_drifted_features=drift_metrics["n_drifted"],
            drifted_features=drift_metrics["drifted_features"],
            feature_drift_scores=drift_metrics["feature_scores"],
            report_html=report.get_html() if generate_report else None,
        )

        if has_drift:
            logger.warning(
                f"Data drift detected! {result.n_drifted_features} features "
                f"({result.drift_share:.1%}) show significant drift"
            )
        else:
            logger.info(
                f"No significant drift detected. "
                f"{result.n_drifted_features} features ({result.drift_share:.1%}) "
                f"show minor drift"
            )

        return result

    def _create_column_mapping(self) -> ColumnMapping:
        """Create Evidently column mapping."""
        numerical_features = [
            f for f in PRE_CAMPAIGN_FEATURES if f not in CATEGORICAL_FEATURES
        ]

        return ColumnMapping(
            numerical_features=numerical_features,
            categorical_features=CATEGORICAL_FEATURES,
        )

    def _extract_drift_metrics(self, result_dict: dict[str, Any]) -> dict[str, Any]:
        """Extract drift metrics from Evidently report."""
        metrics = result_dict.get("metrics", [])

        # Find dataset drift metric
        dataset_drift = None
        for metric in metrics:
            if metric.get("metric") == "DatasetDriftMetric":
                dataset_drift = metric.get("result", {})
                break

        if dataset_drift is None:
            return {
                "drift_share": 0.0,
                "n_drifted": 0,
                "drifted_features": [],
                "feature_scores": {},
            }

        drift_share = dataset_drift.get("share_of_drifted_columns", 0.0)
        n_drifted = dataset_drift.get("number_of_drifted_columns", 0)

        # Extract per-feature drift
        drift_by_columns = dataset_drift.get("drift_by_columns", {})
        drifted_features = []
        feature_scores = {}

        for feature, info in drift_by_columns.items():
            score = info.get("drift_score", 0.0)
            feature_scores[feature] = score
            if info.get("drift_detected", False):
                drifted_features.append(feature)

        return {
            "drift_share": drift_share,
            "n_drifted": n_drifted,
            "drifted_features": drifted_features,
            "feature_scores": feature_scores,
        }

    def compare_distributions(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        feature: str,
    ) -> dict[str, Any]:
        """
        Compare distribution of a single feature.

        Args:
            reference_data: Reference dataset
            current_data: Current dataset
            feature: Feature name to compare

        Returns:
            Distribution comparison statistics
        """
        ref_values = reference_data[feature]
        cur_values = current_data[feature]

        comparison = {
            "feature": feature,
            "reference_mean": ref_values.mean(),
            "current_mean": cur_values.mean(),
            "reference_std": ref_values.std(),
            "current_std": cur_values.std(),
            "reference_median": ref_values.median(),
            "current_median": cur_values.median(),
            "mean_shift": cur_values.mean() - ref_values.mean(),
            "std_ratio": cur_values.std() / ref_values.std() if ref_values.std() > 0 else 0,
        }

        return comparison
