"""Unit tests for monitoring module."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.data_sim.generator import DataGenerator, GeneratorConfig
from src.monitoring.drift import DataDriftDetector, DriftConfig, DriftResult
from src.monitoring.reports import ReportGenerator


class TestDriftConfig:
    """Tests for DriftConfig."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = DriftConfig()
        assert config.dataset_drift_threshold == 0.50
        assert config.column_drift_threshold == 0.10
        assert config.stattest == "ks"


class TestDataDriftDetector:
    """Tests for DataDriftDetector class."""

    @pytest.fixture
    def reference_data(self) -> pd.DataFrame:
        """Generate reference dataset."""
        generator = DataGenerator(GeneratorConfig(n_samples=500, random_seed=42))
        return generator.generate()[PRE_CAMPAIGN_FEATURES]

    @pytest.fixture
    def similar_data(self) -> pd.DataFrame:
        """Generate similar dataset (no drift)."""
        generator = DataGenerator(GeneratorConfig(n_samples=500, random_seed=43))
        return generator.generate()[PRE_CAMPAIGN_FEATURES]

    @pytest.fixture
    def drifted_data(self, reference_data: pd.DataFrame) -> pd.DataFrame:
        """Generate drifted dataset."""
        drifted = reference_data.copy()
        # Add significant drift to multiple features
        for col in PRE_CAMPAIGN_FEATURES[:40]:  # Drift 40 features
            drifted[col] = drifted[col] + np.random.randn(len(drifted)) * 10
        return drifted

    def test_detect_no_drift(
        self, reference_data: pd.DataFrame, similar_data: pd.DataFrame
    ) -> None:
        """Test drift detection with similar distributions."""
        detector = DataDriftDetector()
        result = detector.detect_drift(
            reference_data, similar_data, generate_report=False
        )

        assert isinstance(result, DriftResult)
        # Similar data should have low drift share
        assert result.drift_share < 0.50

    def test_detect_with_drift(
        self, reference_data: pd.DataFrame, drifted_data: pd.DataFrame
    ) -> None:
        """Test drift detection with drifted data."""
        detector = DataDriftDetector()
        result = detector.detect_drift(
            reference_data, drifted_data, generate_report=False
        )

        assert isinstance(result, DriftResult)
        # Drifted data should be detected
        assert result.drift_share > 0.30
        assert result.n_drifted_features > 0

    def test_detect_generates_report(
        self, reference_data: pd.DataFrame, similar_data: pd.DataFrame
    ) -> None:
        """Test that HTML report is generated when requested."""
        detector = DataDriftDetector()
        result = detector.detect_drift(
            reference_data, similar_data, generate_report=True
        )

        assert result.report_html is not None
        assert "<html>" in result.report_html.lower()

    def test_detect_no_report(
        self, reference_data: pd.DataFrame, similar_data: pd.DataFrame
    ) -> None:
        """Test that report is not generated when not requested."""
        detector = DataDriftDetector()
        result = detector.detect_drift(
            reference_data, similar_data, generate_report=False
        )

        assert result.report_html is None

    def test_custom_threshold(
        self, reference_data: pd.DataFrame, similar_data: pd.DataFrame
    ) -> None:
        """Test with custom drift threshold."""
        config = DriftConfig(dataset_drift_threshold=0.10)  # Very strict
        detector = DataDriftDetector(config)

        result = detector.detect_drift(
            reference_data, similar_data, generate_report=False
        )

        # With strict threshold, might detect drift
        assert isinstance(result, DriftResult)

    def test_feature_drift_scores(
        self, reference_data: pd.DataFrame, similar_data: pd.DataFrame
    ) -> None:
        """Test that feature drift scores are returned."""
        detector = DataDriftDetector()
        result = detector.detect_drift(
            reference_data, similar_data, generate_report=False
        )

        # Should have scores for most features
        assert len(result.feature_drift_scores) > 0

    def test_compare_distributions(
        self, reference_data: pd.DataFrame, similar_data: pd.DataFrame
    ) -> None:
        """Test distribution comparison for single feature."""
        detector = DataDriftDetector()
        comparison = detector.compare_distributions(
            reference_data, similar_data, "g1_1"
        )

        assert "feature" in comparison
        assert comparison["feature"] == "g1_1"
        assert "reference_mean" in comparison
        assert "current_mean" in comparison
        assert "mean_shift" in comparison


class TestReportGenerator:
    """Tests for ReportGenerator class."""

    @pytest.fixture
    def sample_data(self) -> pd.DataFrame:
        """Generate sample dataset."""
        generator = DataGenerator(GeneratorConfig(n_samples=100, random_seed=42))
        return generator.generate()

    @pytest.fixture
    def sample_metrics(self) -> dict:
        """Generate sample metrics."""
        return {
            "accuracy": 0.59,
            "precision_macro": 0.58,
            "recall_macro": 0.57,
            "f1_macro": 0.575,
            "total_profit": 5000.0,
            "profit_per_prediction": 50.0,
            "profit_lift": 6.32,
            "value_capture_rate": 0.65,
            "targeting_accuracy": 0.77,
        }

    def test_generate_data_drift_report(self, sample_data: pd.DataFrame) -> None:
        """Test data drift report generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            reference = sample_data[PRE_CAMPAIGN_FEATURES].iloc[:50]
            current = sample_data[PRE_CAMPAIGN_FEATURES].iloc[50:]

            path = generator.generate_data_drift_report(
                reference, current, "v1.0.0"
            )

            assert Path(path).exists()
            assert "data_drift_report" in path
            assert path.endswith(".html")

    def test_generate_data_quality_report(self, sample_data: pd.DataFrame) -> None:
        """Test data quality report generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            path = generator.generate_data_quality_report(sample_data, "v1.0.0")

            assert Path(path).exists()
            assert "data_quality_report" in path

    def test_generate_performance_report(self, sample_metrics: dict) -> None:
        """Test performance report generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            path = generator.generate_performance_report(sample_metrics, "v1.0.0")

            assert Path(path).exists()

            # Check content
            content = Path(path).read_text()
            assert "v1.0.0" in content
            assert "59" in content  # accuracy
            assert "6.32" in content  # profit lift

    def test_generate_model_comparison_report(self, sample_metrics: dict) -> None:
        """Test model comparison report generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            current_metrics = sample_metrics.copy()
            new_metrics = sample_metrics.copy()
            new_metrics["accuracy"] = 0.62  # Improved
            new_metrics["profit_lift"] = 7.0  # Improved

            path = generator.generate_model_comparison_report(
                current_metrics, new_metrics, "v1.0.0", "v1.1.0"
            )

            assert Path(path).exists()

            content = Path(path).read_text()
            assert "v1.0.0" in content
            assert "v1.1.0" in content
            assert "DEPLOY" in content  # Should recommend deploy

    def test_comparison_report_reject(self, sample_metrics: dict) -> None:
        """Test comparison report with rejection recommendation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            current_metrics = sample_metrics.copy()
            new_metrics = sample_metrics.copy()
            new_metrics["accuracy"] = 0.50  # Worse
            new_metrics["profit_lift"] = 4.0  # Worse

            path = generator.generate_model_comparison_report(
                current_metrics, new_metrics, "v1.0.0", "v1.1.0"
            )

            content = Path(path).read_text()
            assert "REJECT" in content

    def test_output_directory_creation(self) -> None:
        """Test that output directory is created if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_dir = Path(tmpdir) / "nested" / "reports"
            generator = ReportGenerator(output_dir=nested_dir)

            assert nested_dir.exists()
