"""Synthetic data generator for customer group comparisons."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.random import Generator

from src.common.constants import (
    C_FEATURES,
    CATEGORICAL_FEATURES,
    G1_FEATURES,
    G2_FEATURES,
    POST_CAMPAIGN_FEATURES,
)


@dataclass
class GeneratorConfig:
    """Configuration for synthetic data generation."""

    n_samples: int = 1000
    random_seed: int = 42

    # Feature distribution parameters (mean, std)
    g_feature_params: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "default": (10.0, 15.0),  # Default for g1/g2 features
            "ratio": (2.5, 1.5),  # For ratio-like features (g1_1, g2_1, etc.)
            "diff": (0.0, 10.0),  # For difference features (g1_10-12, g2_10-12)
            "continuous": (3.0, 1.5),  # For continuous metrics
            "small": (0.5, 0.3),  # For small positive values
        }
    )

    c_feature_params: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "default": (2.0, 1.5),
            "diff": (0.0, 8.0),
            "categorical_c5": (0.3, None),  # Probability of 1
            "categorical_c6": (0.2, None),
            "categorical_c7": (0.15, None),
            "categorical_c8": (0.5, None),
            "categorical_c24": (0.1, None),
        }
    )

    # Target distribution (probabilities for classes 0, 1, 2)
    target_probs: tuple[float, float, float] = (0.40, 0.30, 0.30)


class DataGenerator:
    """Generate synthetic customer group comparison data."""

    def __init__(self, config: GeneratorConfig | None = None) -> None:
        """Initialize generator with configuration."""
        self.config = config or GeneratorConfig()
        self.rng: Generator = np.random.default_rng(self.config.random_seed)

    def generate(self) -> pd.DataFrame:
        """Generate synthetic dataset."""
        n = self.config.n_samples

        data: dict[str, np.ndarray] = {}

        # Generate comparison_id
        data["comparison_id"] = np.arange(n)

        # Generate Group 1 features (g1_1 to g1_20)
        data.update(self._generate_group_features(G1_FEATURES, "g1"))

        # Generate Group 2 features (g2_1 to g2_20)
        data.update(self._generate_group_features(G2_FEATURES, "g2"))

        # Generate comparison features (c_1 to c_27)
        data.update(self._generate_comparison_features())

        # Generate post-campaign features
        data.update(self._generate_post_campaign_features())

        # Generate target variable
        data["target"] = self._generate_target()

        # Add is_spurious flag (all False for clean data)
        data["is_spurious"] = np.zeros(n, dtype=bool)

        df = pd.DataFrame(data)
        return df

    def _generate_group_features(
        self, features: list[str], prefix: str
    ) -> dict[str, np.ndarray]:
        """Generate features for a customer group."""
        n = self.config.n_samples
        params = self.config.g_feature_params
        data: dict[str, np.ndarray] = {}

        for i, feature in enumerate(features, 1):
            if i == 1:
                # First feature is often a ratio
                mean, std = params["ratio"]
                data[feature] = self.rng.normal(mean, std, n).clip(0.5, 15)
            elif i in range(2, 10):
                # Integer counts
                mean, std = params["default"]
                data[feature] = self.rng.normal(mean, std, n).clip(0, 50).round()
            elif i in range(10, 13):
                # Difference features (can be negative)
                mean, std = params["diff"]
                data[feature] = self.rng.normal(mean, std, n).round()
            elif i in range(13, 15):
                # Continuous metrics
                mean, std = params["continuous"]
                data[feature] = self.rng.normal(mean, std, n).clip(0.5, 6)
            elif i in range(15, 18):
                # Larger continuous values
                data[feature] = self.rng.normal(8.0, 4.0, n).clip(0, 20)
            elif i in range(18, 20):
                # Small positive continuous
                mean, std = params["small"]
                data[feature] = self.rng.exponential(mean, n).clip(0, 3)
            else:
                # Very small values
                data[feature] = self.rng.exponential(0.1, n).clip(0, 1)

        return data

    def _generate_comparison_features(self) -> dict[str, np.ndarray]:
        """Generate comparison features c_1 to c_27."""
        n = self.config.n_samples
        params = self.config.c_feature_params
        data: dict[str, np.ndarray] = {}

        for i, feature in enumerate(C_FEATURES, 1):
            if feature in CATEGORICAL_FEATURES:
                # Categorical features (binary 0/1)
                cat_key = f"categorical_{feature}"
                prob = params.get(cat_key, ("default", None))[0]
                if isinstance(prob, str):
                    prob = 0.3
                data[feature] = self.rng.binomial(1, prob, n)
            elif i in range(1, 5):
                # First few continuous features
                mean, std = params["default"]
                data[feature] = self.rng.normal(mean, std, n).clip(0, 8)
            elif i in range(9, 17):
                # Difference-like features (can be negative)
                mean, std = params["diff"]
                data[feature] = self.rng.normal(mean, std, n)
            elif i in range(17, 24):
                # Small continuous values
                data[feature] = self.rng.normal(0.5, 0.8, n).clip(-2, 3)
            elif i in range(25, 28):
                # Various continuous
                data[feature] = self.rng.normal(0, 3, n)
            else:
                # Default continuous
                data[feature] = self.rng.normal(1, 2, n)

        return data

    def _generate_post_campaign_features(self) -> dict[str, np.ndarray]:
        """Generate post-campaign features g1_21, g2_21, c_28."""
        n = self.config.n_samples
        data: dict[str, np.ndarray] = {}

        for feature in POST_CAMPAIGN_FEATURES:
            if feature.startswith("g"):
                # Group post-campaign outcome
                data[feature] = self.rng.normal(0.5, 0.3, n).clip(0, 1.5)
            else:
                # Comparison post-campaign feature
                data[feature] = self.rng.normal(0, 0.1, n)

        return data

    def _generate_target(self) -> np.ndarray:
        """Generate target variable with specified class distribution."""
        n = self.config.n_samples
        probs = self.config.target_probs
        return self.rng.choice([0, 1, 2], size=n, p=probs)

    def set_seed(self, seed: int) -> None:
        """Reset random generator with new seed."""
        self.config.random_seed = seed
        self.rng = np.random.default_rng(seed)
