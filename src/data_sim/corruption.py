"""Data corruption module for injecting spurious data."""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from numpy.random import Generator

from src.common.constants import (
    CATEGORICAL_FEATURES,
    PRE_CAMPAIGN_FEATURES,
)


class CorruptionType(str, Enum):
    """Types of data corruption."""

    OUT_OF_RANGE = "out_of_range"
    NULL_VALUES = "null_values"
    DISTRIBUTION_DRIFT = "distribution_drift"


@dataclass
class CorruptionConfig:
    """Configuration for data corruption."""

    corruption_rate: float = 0.30  # 30% of rows will be spurious
    random_seed: int = 42

    # Distribution of corruption types among spurious rows
    corruption_type_weights: dict[CorruptionType, float] = field(
        default_factory=lambda: {
            CorruptionType.OUT_OF_RANGE: 0.40,
            CorruptionType.NULL_VALUES: 0.30,
            CorruptionType.DISTRIBUTION_DRIFT: 0.30,
        }
    )

    # Out of range parameters
    out_of_range_multiplier: float = 5.0  # How far outside normal range
    out_of_range_features_pct: float = 0.20  # % of features to corrupt per row

    # Null value parameters
    null_features_pct: float = 0.15  # % of features to null per row

    # Distribution drift parameters
    drift_shift_factor: float = 3.0  # Standard deviations to shift
    drift_features_pct: float = 0.30  # % of features to drift per row


class DataCorruptor:
    """Inject spurious data into clean datasets."""

    def __init__(self, config: CorruptionConfig | None = None) -> None:
        """Initialize corruptor with configuration."""
        self.config = config or CorruptionConfig()
        self.rng: Generator = np.random.default_rng(self.config.random_seed)

    def corrupt(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Inject spurious data into DataFrame.

        Args:
            df: Clean DataFrame with is_spurious column set to False

        Returns:
            DataFrame with corrupted rows marked is_spurious=True
        """
        df = df.copy()
        n_rows = len(df)
        n_corrupt = int(n_rows * self.config.corruption_rate)

        if n_corrupt == 0:
            return df

        # Select rows to corrupt
        corrupt_indices = self.rng.choice(n_rows, size=n_corrupt, replace=False)

        # Determine corruption type for each selected row
        corruption_types = self._assign_corruption_types(n_corrupt)

        # Apply corruption to each selected row
        for idx, corruption_type in zip(corrupt_indices, corruption_types):
            df = self._apply_corruption(df, idx, corruption_type)

        # Mark corrupted rows
        df.loc[corrupt_indices, "is_spurious"] = True

        return df

    def _assign_corruption_types(self, n_corrupt: int) -> list[CorruptionType]:
        """Assign corruption types based on configured weights."""
        types = list(self.config.corruption_type_weights.keys())
        weights = list(self.config.corruption_type_weights.values())

        # Normalize weights
        total = sum(weights)
        probs = [w / total for w in weights]

        return list(self.rng.choice(types, size=n_corrupt, p=probs))

    def _apply_corruption(
        self, df: pd.DataFrame, idx: int, corruption_type: CorruptionType
    ) -> pd.DataFrame:
        """Apply specific corruption type to a row."""
        if corruption_type == CorruptionType.OUT_OF_RANGE:
            df = self._apply_out_of_range(df, idx)
        elif corruption_type == CorruptionType.NULL_VALUES:
            df = self._apply_null_values(df, idx)
        elif corruption_type == CorruptionType.DISTRIBUTION_DRIFT:
            df = self._apply_distribution_drift(df, idx)

        return df

    def _apply_out_of_range(self, df: pd.DataFrame, idx: int) -> pd.DataFrame:
        """Corrupt row with out-of-range values."""
        features = self._select_features_to_corrupt(
            self.config.out_of_range_features_pct
        )

        for feature in features:
            if feature in CATEGORICAL_FEATURES:
                # For categorical, use invalid value
                df.loc[idx, feature] = self.rng.choice([99, -1, 1000])
            else:
                # For continuous, multiply by large factor with random sign
                current_val = df.loc[idx, feature]
                if pd.isna(current_val) or current_val == 0:
                    current_val = 1.0
                sign = self.rng.choice([-1, 1])
                df.loc[idx, feature] = (
                    current_val * self.config.out_of_range_multiplier * sign * 10
                )

        return df

    def _apply_null_values(self, df: pd.DataFrame, idx: int) -> pd.DataFrame:
        """Corrupt row by setting values to null."""
        features = self._select_features_to_corrupt(self.config.null_features_pct)

        for feature in features:
            df.loc[idx, feature] = np.nan

        return df

    def _apply_distribution_drift(self, df: pd.DataFrame, idx: int) -> pd.DataFrame:
        """Corrupt row with distribution-shifted values."""
        features = self._select_features_to_corrupt(self.config.drift_features_pct)

        for feature in features:
            if feature in CATEGORICAL_FEATURES:
                # Flip categorical value
                current = df.loc[idx, feature]
                df.loc[idx, feature] = 1 - current if current in [0, 1] else 0
            else:
                # Shift by multiple standard deviations
                col_std = df[feature].std()
                if pd.isna(col_std) or col_std == 0:
                    col_std = 1.0
                shift = self.config.drift_shift_factor * col_std
                sign = self.rng.choice([-1, 1])
                df.loc[idx, feature] = df.loc[idx, feature] + (shift * sign)

        return df

    def _select_features_to_corrupt(self, pct: float) -> list[str]:
        """Select random subset of features to corrupt."""
        n_features = max(1, int(len(PRE_CAMPAIGN_FEATURES) * pct))
        return list(
            self.rng.choice(PRE_CAMPAIGN_FEATURES, size=n_features, replace=False)
        )

    def set_seed(self, seed: int) -> None:
        """Reset random generator with new seed."""
        self.config.random_seed = seed
        self.rng = np.random.default_rng(seed)


def corrupt_dataframe(
    df: pd.DataFrame,
    corruption_rate: float = 0.30,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Convenience function to corrupt a DataFrame.

    Args:
        df: Clean DataFrame
        corruption_rate: Fraction of rows to corrupt (default 30%)
        random_seed: Random seed for reproducibility

    Returns:
        DataFrame with spurious data injected
    """
    config = CorruptionConfig(corruption_rate=corruption_rate, random_seed=random_seed)
    corruptor = DataCorruptor(config)
    return corruptor.corrupt(df)
