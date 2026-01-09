"""Simple data simulation via bootstrap sampling with optional drift."""

import numpy as np
import pandas as pd


def generate_data(
    source_path: str = "data/raw/customerGroups.csv",
    n_samples: int = 1000,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic data by bootstrap sampling original dataset.

    Each column is sampled independently with replacement, preserving
    marginal distributions while creating new feature combinations.

    Args:
        source_path: Path to original CSV
        n_samples: Number of rows to generate
        seed: Random seed for reproducibility

    Returns:
        DataFrame with sampled data, with drift applied ~30% of the time
    """
    rng = np.random.default_rng(seed)
    original = pd.read_csv(source_path)

    # Bootstrap sample each column independently
    # TODO: use instead https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sample.html
    data = {
        col: rng.choice(original[col].values, size=n_samples, replace=True)
        for col in original.columns
    }
    df = pd.DataFrame(data)

    # Apply drift with 30% probability
    if rng.binomial(1, 0.3):
        df = _drift_data(df, rng)

    return df


def _drift_data(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Introduce data drift to simulate production distribution shift."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in ['c_5', 'c_6', 'c_7', 'c_8', 'c_24'] if c in df.columns]

    # Apply 1-3 random effects
    effects = rng.choice(
        ['nulls', 'out_of_range', 'mean_shift', 'variance'],
        size=rng.integers(1, 4),
        replace=False
    )

    for effect in effects:
        if effect == 'nulls':
            null_rate = rng.uniform(0.05, 0.15)
            df = df.mask(rng.random(df.shape) < null_rate)

        elif effect == 'out_of_range':
            for col in rng.choice(numeric_cols, size=min(3, len(numeric_cols)), replace=False):
                df.loc[rng.random(len(df)) < 0.15, col] *= rng.choice([-10, 10])
            if categorical_cols:
                cat_col = rng.choice(categorical_cols)
                df.loc[rng.random(len(df)) < 0.10, cat_col] = rng.choice([-1, 99])

        elif effect == 'mean_shift':
            for col in rng.choice(numeric_cols, size=min(5, len(numeric_cols)), replace=False):
                df[col] += df[col].std() * rng.uniform(2, 4) * rng.choice([-1, 1])

        elif effect == 'variance':
            col = rng.choice(numeric_cols)
            df[col] *= rng.uniform(2, 5)

    return df
