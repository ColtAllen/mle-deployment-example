"""Report generation for model monitoring."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import (
    ClassificationPreset,
    DataDriftPreset,
    DataQualityPreset,
)
from evidently.report import Report
from loguru import logger

from src.common.constants import CATEGORICAL_FEATURES, PRE_CAMPAIGN_FEATURES


class ReportGenerator:
    """Generate monitoring reports using EvidentlyAI."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        """Initialize report generator."""
        self.output_dir = Path(output_dir) if output_dir else Path("reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._column_mapping = self._create_column_mapping()

    def generate_data_drift_report(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        version: str,
    ) -> str:
        """
        Generate data drift report.

        Args:
            reference_data: Reference (training) dataset
            current_data: Current dataset
            version: Model version for naming

        Returns:
            Path to generated HTML report
        """
        logger.info(f"Generating data drift report for version {version}")

        report = Report(metrics=[DataDriftPreset()])

        report.run(
            reference_data=reference_data[PRE_CAMPAIGN_FEATURES],
            current_data=current_data[PRE_CAMPAIGN_FEATURES],
            column_mapping=self._column_mapping,
        )

        output_path = self.output_dir / f"data_drift_report_{version}.html"
        report.save_html(str(output_path))

        logger.info(f"Data drift report saved to {output_path}")
        return str(output_path)

    def generate_data_quality_report(
        self,
        data: pd.DataFrame,
        version: str,
    ) -> str:
        """
        Generate data quality report.

        Args:
            data: Dataset to analyze
            version: Version for naming

        Returns:
            Path to generated HTML report
        """
        logger.info(f"Generating data quality report for version {version}")

        report = Report(metrics=[DataQualityPreset()])

        report.run(
            current_data=data[PRE_CAMPAIGN_FEATURES],
            column_mapping=self._column_mapping,
        )

        output_path = self.output_dir / f"data_quality_report_{version}.html"
        report.save_html(str(output_path))

        logger.info(f"Data quality report saved to {output_path}")
        return str(output_path)

    def generate_classification_report(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        version: str,
    ) -> str:
        """
        Generate classification performance report.

        Requires 'target' and 'prediction' columns in both datasets.

        Args:
            reference_data: Reference dataset with predictions
            current_data: Current dataset with predictions
            version: Model version for naming

        Returns:
            Path to generated HTML report
        """
        logger.info(f"Generating classification report for version {version}")

        column_mapping = ColumnMapping(
            target="target",
            prediction="prediction",
        )

        report = Report(metrics=[ClassificationPreset()])

        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=column_mapping,
        )

        output_path = self.output_dir / f"classification_report_{version}.html"
        report.save_html(str(output_path))

        logger.info(f"Classification report saved to {output_path}")
        return str(output_path)

    def generate_performance_report(
        self,
        metrics: dict[str, Any],
        version: str,
    ) -> str:
        """
        Generate simple performance report as HTML.

        Args:
            metrics: Dict of performance metrics
            version: Model version

        Returns:
            Path to generated HTML report
        """
        logger.info(f"Generating performance report for version {version}")

        html_content = self._build_performance_html(metrics, version)

        output_path = self.output_dir / f"performance_report_{version}.html"
        output_path.write_text(html_content)

        logger.info(f"Performance report saved to {output_path}")
        return str(output_path)

    def generate_model_comparison_report(
        self,
        current_metrics: dict[str, Any],
        new_metrics: dict[str, Any],
        current_version: str,
        new_version: str,
    ) -> str:
        """
        Generate model comparison report.

        Args:
            current_metrics: Metrics from current production model
            new_metrics: Metrics from new candidate model
            current_version: Current model version
            new_version: New model version

        Returns:
            Path to generated HTML report
        """
        logger.info(f"Generating comparison report: {current_version} vs {new_version}")

        html_content = self._build_comparison_html(
            current_metrics, new_metrics, current_version, new_version
        )

        output_path = self.output_dir / f"comparison_report_{new_version}.html"
        output_path.write_text(html_content)

        logger.info(f"Comparison report saved to {output_path}")
        return str(output_path)

    def _create_column_mapping(self) -> ColumnMapping:
        """Create Evidently column mapping."""
        numerical_features = [
            f for f in PRE_CAMPAIGN_FEATURES if f not in CATEGORICAL_FEATURES
        ]

        return ColumnMapping(
            numerical_features=numerical_features,
            categorical_features=CATEGORICAL_FEATURES,
        )

    def _build_performance_html(self, metrics: dict[str, Any], version: str) -> str:
        """Build performance report HTML."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Model Performance Report - {version}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; max-width: 600px; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .metric-value {{ font-weight: bold; }}
        .good {{ color: green; }}
        .warning {{ color: orange; }}
        .bad {{ color: red; }}
        .timestamp {{ color: #999; font-size: 12px; }}
    </style>
</head>
<body>
    <h1>Model Performance Report</h1>
    <p>Version: <strong>{version}</strong></p>
    <p class="timestamp">Generated: {timestamp}</p>

    <h2>ML Metrics</h2>
    <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Accuracy</td><td class="metric-value">{metrics.get('accuracy', 0):.4f}</td></tr>
        <tr><td>Precision (macro)</td><td class="metric-value">{metrics.get('precision_macro', 0):.4f}</td></tr>
        <tr><td>Recall (macro)</td><td class="metric-value">{metrics.get('recall_macro', 0):.4f}</td></tr>
        <tr><td>F1 Score (macro)</td><td class="metric-value">{metrics.get('f1_macro', 0):.4f}</td></tr>
    </table>

    <h2>Business Metrics</h2>
    <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Total Profit</td><td class="metric-value">${metrics.get('total_profit', 0):,.2f}</td></tr>
        <tr><td>Profit per Prediction</td><td class="metric-value">${metrics.get('profit_per_prediction', 0):.2f}</td></tr>
        <tr><td>Profit Lift</td><td class="metric-value">{metrics.get('profit_lift', 0):.2f}x</td></tr>
        <tr><td>Value Capture Rate</td><td class="metric-value">{metrics.get('value_capture_rate', 0):.2%}</td></tr>
        <tr><td>Targeting Accuracy</td><td class="metric-value">{metrics.get('targeting_accuracy', 0):.2%}</td></tr>
    </table>
</body>
</html>
"""
        return html

    def _build_comparison_html(
        self,
        current_metrics: dict[str, Any],
        new_metrics: dict[str, Any],
        current_version: str,
        new_version: str,
    ) -> str:
        """Build comparison report HTML."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        def format_diff(old: float, new: float, higher_better: bool = True) -> str:
            diff = new - old
            pct = (diff / old * 100) if old != 0 else 0
            sign = "+" if diff > 0 else ""
            css_class = "good" if (diff > 0) == higher_better else "bad"
            return f'<span class="{css_class}">{sign}{diff:.4f} ({sign}{pct:.1f}%)</span>'

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Model Comparison Report - {new_version}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; max-width: 800px; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .good {{ color: green; font-weight: bold; }}
        .bad {{ color: red; font-weight: bold; }}
        .timestamp {{ color: #999; font-size: 12px; }}
        .recommendation {{ padding: 20px; margin: 20px 0; border-radius: 5px; }}
        .recommend-deploy {{ background-color: #d4edda; border: 1px solid #c3e6cb; }}
        .recommend-reject {{ background-color: #f8d7da; border: 1px solid #f5c6cb; }}
    </style>
</head>
<body>
    <h1>Model Comparison Report</h1>
    <p>Comparing: <strong>{current_version}</strong> (current) vs <strong>{new_version}</strong> (new)</p>
    <p class="timestamp">Generated: {timestamp}</p>

    <h2>ML Metrics</h2>
    <table>
        <tr><th>Metric</th><th>Current</th><th>New</th><th>Change</th></tr>
        <tr>
            <td>Accuracy</td>
            <td>{current_metrics.get('accuracy', 0):.4f}</td>
            <td>{new_metrics.get('accuracy', 0):.4f}</td>
            <td>{format_diff(current_metrics.get('accuracy', 0), new_metrics.get('accuracy', 0))}</td>
        </tr>
        <tr>
            <td>Precision (macro)</td>
            <td>{current_metrics.get('precision_macro', 0):.4f}</td>
            <td>{new_metrics.get('precision_macro', 0):.4f}</td>
            <td>{format_diff(current_metrics.get('precision_macro', 0), new_metrics.get('precision_macro', 0))}</td>
        </tr>
        <tr>
            <td>Recall (macro)</td>
            <td>{current_metrics.get('recall_macro', 0):.4f}</td>
            <td>{new_metrics.get('recall_macro', 0):.4f}</td>
            <td>{format_diff(current_metrics.get('recall_macro', 0), new_metrics.get('recall_macro', 0))}</td>
        </tr>
    </table>

    <h2>Business Metrics</h2>
    <table>
        <tr><th>Metric</th><th>Current</th><th>New</th><th>Change</th></tr>
        <tr>
            <td>Total Profit</td>
            <td>${current_metrics.get('total_profit', 0):,.2f}</td>
            <td>${new_metrics.get('total_profit', 0):,.2f}</td>
            <td>{format_diff(current_metrics.get('total_profit', 0), new_metrics.get('total_profit', 0))}</td>
        </tr>
        <tr>
            <td>Profit Lift</td>
            <td>{current_metrics.get('profit_lift', 0):.2f}x</td>
            <td>{new_metrics.get('profit_lift', 0):.2f}x</td>
            <td>{format_diff(current_metrics.get('profit_lift', 0), new_metrics.get('profit_lift', 0))}</td>
        </tr>
        <tr>
            <td>Targeting Accuracy</td>
            <td>{current_metrics.get('targeting_accuracy', 0):.2%}</td>
            <td>{new_metrics.get('targeting_accuracy', 0):.2%}</td>
            <td>{format_diff(current_metrics.get('targeting_accuracy', 0), new_metrics.get('targeting_accuracy', 0))}</td>
        </tr>
    </table>

    <h2>Recommendation</h2>
    {"<div class='recommendation recommend-deploy'><strong>✅ DEPLOY:</strong> New model shows improvement.</div>"
     if new_metrics.get('accuracy', 0) >= current_metrics.get('accuracy', 0) and new_metrics.get('profit_lift', 0) >= current_metrics.get('profit_lift', 0)
     else "<div class='recommendation recommend-reject'><strong>❌ REJECT:</strong> New model does not improve on current model.</div>"}
</body>
</html>
"""
        return html
