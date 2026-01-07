"""Unit tests for data simulation module."""

import numpy as np
import pandas as pd
import pytest

from src.common.constants import (
    CATEGORICAL_FEATURES,
    POST_CAMPAIGN_FEATURES,
    PRE_CAMPAIGN_FEATURES,
)
from src.data_sim.corruption import (
    CorruptionConfig,
    CorruptionType,
    DataCorruptor,
    corrupt_dataframe,
)
from src.data_sim.generator import DataGenerator, GeneratorConfig


class TestDataGenerator:
    """Tests for DataGenerator class."""

    def test_generate_default_config(self) -> None:
        """Test generation with default configuration."""
        generator = DataGenerator()
        df = generator.generate()

        assert len(df) == 1000
        assert "comparison_id" in df.columns
        assert "target" in df.columns
        assert "is_spurious" in df.columns

    def test_generate_custom_samples(self) -> None:
        """Test generation with custom sample count."""
        config = GeneratorConfig(n_samples=500, random_seed=42)
        generator = DataGenerator(config)
        df = generator.generate()

        assert len(df) == 500

    def test_generate_has_all_features(self) -> None:
        """Test that all required features are present."""
        generator = DataGenerator(GeneratorConfig(n_samples=100))
        df = generator.generate()

        # Check pre-campaign features
        for feature in PRE_CAMPAIGN_FEATURES:
            assert feature in df.columns, f"Missing feature: {feature}"

        # Check post-campaign features
        for feature in POST_CAMPAIGN_FEATURES:
            assert feature in df.columns, f"Missing feature: {feature}"

    def test_generate_comparison_id_unique(self) -> None:
        """Test that comparison_id is unique."""
        generator = DataGenerator(GeneratorConfig(n_samples=100))
        df = generator.generate()

        assert df["comparison_id"].is_unique

    def test_generate_target_values(self) -> None:
        """Test that target values are valid."""
        generator = DataGenerator(GeneratorConfig(n_samples=1000))
        df = generator.generate()

        assert df["target"].isin([0, 1, 2]).all()

    def test_generate_target_distribution(self) -> None:
        """Test that target distribution roughly matches config."""
        config = GeneratorConfig(
            n_samples=10000,
            random_seed=42,
            target_probs=(0.4, 0.3, 0.3),
        )
        generator = DataGenerator(config)
        df = generator.generate()

        counts = df["target"].value_counts(normalize=True).sort_index()
        assert abs(counts[0] - 0.4) < 0.05
        assert abs(counts[1] - 0.3) < 0.05
        assert abs(counts[2] - 0.3) < 0.05

    def test_generate_categorical_features(self) -> None:
        """Test that categorical features have valid values."""
        generator = DataGenerator(GeneratorConfig(n_samples=100))
        df = generator.generate()

        for feature in CATEGORICAL_FEATURES:
            # Categorical features should be binary (0 or 1)
            assert df[feature].isin([0, 1]).all(), f"Invalid values in {feature}"

    def test_generate_is_spurious_false(self) -> None:
        """Test that clean data has is_spurious=False."""
        generator = DataGenerator(GeneratorConfig(n_samples=100))
        df = generator.generate()

        assert not df["is_spurious"].any()

    def test_generate_reproducibility(self) -> None:
        """Test that same seed produces same data."""
        config = GeneratorConfig(n_samples=100, random_seed=42)

        gen1 = DataGenerator(config)
        df1 = gen1.generate()

        gen2 = DataGenerator(config)
        df2 = gen2.generate()

        pd.testing.assert_frame_equal(df1, df2)

    def test_generate_different_seeds(self) -> None:
        """Test that different seeds produce different data."""
        config1 = GeneratorConfig(n_samples=100, random_seed=42)
        config2 = GeneratorConfig(n_samples=100, random_seed=123)

        df1 = DataGenerator(config1).generate()
        df2 = DataGenerator(config2).generate()

        # Data should be different
        assert not df1["g1_1"].equals(df2["g1_1"])

    def test_set_seed(self) -> None:
        """Test setting a new seed."""
        generator = DataGenerator(GeneratorConfig(n_samples=100, random_seed=42))
        df1 = generator.generate()

        generator.set_seed(42)
        df2 = generator.generate()

        pd.testing.assert_frame_equal(df1, df2)


class TestDataCorruptor:
    """Tests for DataCorruptor class."""

    @pytest.fixture
    def clean_df(self) -> pd.DataFrame:
        """Generate clean DataFrame for testing."""
        generator = DataGenerator(GeneratorConfig(n_samples=100, random_seed=42))
        return generator.generate()

    def test_corrupt_default_rate(self, clean_df: pd.DataFrame) -> None:
        """Test corruption with default 30% rate."""
        corruptor = DataCorruptor()
        corrupted = corruptor.corrupt(clean_df)

        n_spurious = corrupted["is_spurious"].sum()
        expected = int(len(clean_df) * 0.30)

        assert n_spurious == expected

    def test_corrupt_custom_rate(self, clean_df: pd.DataFrame) -> None:
        """Test corruption with custom rate."""
        config = CorruptionConfig(corruption_rate=0.50)
        corruptor = DataCorruptor(config)
        corrupted = corruptor.corrupt(clean_df)

        n_spurious = corrupted["is_spurious"].sum()
        expected = int(len(clean_df) * 0.50)

        assert n_spurious == expected

    def test_corrupt_zero_rate(self, clean_df: pd.DataFrame) -> None:
        """Test no corruption with zero rate."""
        config = CorruptionConfig(corruption_rate=0.0)
        corruptor = DataCorruptor(config)
        corrupted = corruptor.corrupt(clean_df)

        assert not corrupted["is_spurious"].any()

    def test_corrupt_marks_is_spurious(self, clean_df: pd.DataFrame) -> None:
        """Test that corrupted rows are marked."""
        corruptor = DataCorruptor(CorruptionConfig(corruption_rate=0.30, random_seed=42))
        corrupted = corruptor.corrupt(clean_df)

        # Corrupted rows should be marked
        assert corrupted["is_spurious"].sum() > 0

        # Non-corrupted rows should remain False
        assert (corrupted["is_spurious"] == False).sum() == int(len(clean_df) * 0.70)  # noqa: E712

    def test_corrupt_reproducibility(self, clean_df: pd.DataFrame) -> None:
        """Test that same seed produces same corruption."""
        config = CorruptionConfig(corruption_rate=0.30, random_seed=42)

        corruptor1 = DataCorruptor(config)
        corrupted1 = corruptor1.corrupt(clean_df.copy())

        corruptor2 = DataCorruptor(config)
        corrupted2 = corruptor2.corrupt(clean_df.copy())

        pd.testing.assert_frame_equal(corrupted1, corrupted2)

    def test_corrupt_out_of_range_type(self, clean_df: pd.DataFrame) -> None:
        """Test out-of-range corruption type."""
        config = CorruptionConfig(
            corruption_rate=0.20,
            random_seed=42,
            corruption_type_weights={
                CorruptionType.OUT_OF_RANGE: 1.0,
                CorruptionType.NULL_VALUES: 0.0,
                CorruptionType.DISTRIBUTION_DRIFT: 0.0,
            },
        )
        corruptor = DataCorruptor(config)
        corrupted = corruptor.corrupt(clean_df)

        # Check that spurious rows have extreme values
        spurious_rows = corrupted[corrupted["is_spurious"]]
        assert len(spurious_rows) > 0

    def test_corrupt_null_values_type(self, clean_df: pd.DataFrame) -> None:
        """Test null values corruption type."""
        config = CorruptionConfig(
            corruption_rate=0.20,
            random_seed=42,
            corruption_type_weights={
                CorruptionType.OUT_OF_RANGE: 0.0,
                CorruptionType.NULL_VALUES: 1.0,
                CorruptionType.DISTRIBUTION_DRIFT: 0.0,
            },
        )
        corruptor = DataCorruptor(config)
        corrupted = corruptor.corrupt(clean_df)

        # Check that spurious rows have null values
        spurious_rows = corrupted[corrupted["is_spurious"]]
        has_nulls = spurious_rows[PRE_CAMPAIGN_FEATURES].isnull().any(axis=1)
        assert has_nulls.all()

    def test_corrupt_distribution_drift_type(self, clean_df: pd.DataFrame) -> None:
        """Test distribution drift corruption type."""
        config = CorruptionConfig(
            corruption_rate=0.20,
            random_seed=42,
            corruption_type_weights={
                CorruptionType.OUT_OF_RANGE: 0.0,
                CorruptionType.NULL_VALUES: 0.0,
                CorruptionType.DISTRIBUTION_DRIFT: 1.0,
            },
        )
        corruptor = DataCorruptor(config)
        corrupted = corruptor.corrupt(clean_df)

        # Just verify corruption occurred
        assert corrupted["is_spurious"].sum() > 0

    def test_corrupt_preserves_comparison_id(self, clean_df: pd.DataFrame) -> None:
        """Test that comparison_id is preserved."""
        corruptor = DataCorruptor()
        corrupted = corruptor.corrupt(clean_df)

        pd.testing.assert_series_equal(
            clean_df["comparison_id"], corrupted["comparison_id"]
        )

    def test_corrupt_preserves_target(self, clean_df: pd.DataFrame) -> None:
        """Test that target values are preserved."""
        corruptor = DataCorruptor()
        corrupted = corruptor.corrupt(clean_df)

        pd.testing.assert_series_equal(clean_df["target"], corrupted["target"])


class TestCorruptDataframeFunction:
    """Tests for corrupt_dataframe convenience function."""

    def test_corrupt_dataframe_basic(self) -> None:
        """Test basic usage of corrupt_dataframe function."""
        generator = DataGenerator(GeneratorConfig(n_samples=100, random_seed=42))
        clean_df = generator.generate()

        corrupted = corrupt_dataframe(clean_df, corruption_rate=0.30, random_seed=42)

        assert corrupted["is_spurious"].sum() == 30

    def test_corrupt_dataframe_custom_rate(self) -> None:
        """Test corrupt_dataframe with custom rate."""
        generator = DataGenerator(GeneratorConfig(n_samples=100, random_seed=42))
        clean_df = generator.generate()

        corrupted = corrupt_dataframe(clean_df, corruption_rate=0.10)

        assert corrupted["is_spurious"].sum() == 10


class TestIntegration:
    """Integration tests for data simulation pipeline."""

    def test_generate_and_corrupt_pipeline(self) -> None:
        """Test full pipeline: generate then corrupt."""
        # Generate clean data
        gen_config = GeneratorConfig(n_samples=1000, random_seed=42)
        generator = DataGenerator(gen_config)
        clean_df = generator.generate()

        assert not clean_df["is_spurious"].any()
        assert clean_df["target"].isin([0, 1, 2]).all()

        # Corrupt data
        corrupt_config = CorruptionConfig(corruption_rate=0.30, random_seed=43)
        corruptor = DataCorruptor(corrupt_config)
        corrupted_df = corruptor.corrupt(clean_df)

        # Verify corruption
        n_spurious = corrupted_df["is_spurious"].sum()
        assert n_spurious == 300

        # Verify data integrity
        assert len(corrupted_df) == 1000
        assert corrupted_df["comparison_id"].is_unique
        assert corrupted_df["target"].isin([0, 1, 2]).all()

    def test_data_quality_degradation(self) -> None:
        """Test that corruption degrades data quality."""
        generator = DataGenerator(GeneratorConfig(n_samples=1000, random_seed=42))
        clean_df = generator.generate()

        # Count nulls in clean data (should be 0)
        clean_nulls = clean_df[PRE_CAMPAIGN_FEATURES].isnull().sum().sum()
        assert clean_nulls == 0

        # Corrupt with null injection
        config = CorruptionConfig(
            corruption_rate=0.30,
            random_seed=42,
            corruption_type_weights={
                CorruptionType.NULL_VALUES: 1.0,
                CorruptionType.OUT_OF_RANGE: 0.0,
                CorruptionType.DISTRIBUTION_DRIFT: 0.0,
            },
        )
        corruptor = DataCorruptor(config)
        corrupted_df = corruptor.corrupt(clean_df)

        # Count nulls in corrupted data (should be > 0)
        corrupted_nulls = corrupted_df[PRE_CAMPAIGN_FEATURES].isnull().sum().sum()
        assert corrupted_nulls > 0
