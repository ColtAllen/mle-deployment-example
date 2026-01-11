"""Synthetic data generation utilities."""

import io

import numpy as np
import pandas as pd
from google.cloud import storage

__all__ = ["generate_data", "load_from_gcs"]


def generate_data(
    *,
    source_path: str,
    n_samples: int,
    gcs_bucket: str | None,
    seed: int | None,
    drift_probability: float,
) -> pd.DataFrame:
    """Generate synthetic data by bootstrap sampling.

    Each column is sampled independently with replacement, preserving
    marginal distributions while creating new feature combinations.

    Args:
        source_path: Local path or GCS blob path to source CSV
        n_samples: Number of rows to generate
        gcs_bucket: GCS bucket name if source_path is a GCS blob path
        seed: Random seed (None for random)
        drift_probability: Chance of applying drift

    Returns:
        DataFrame with sampled data
    """
    if gcs_bucket is None:
        source = pd.read_csv(source_path)
    else:
        source = load_from_gcs(bucket=gcs_bucket, blob_path=source_path)

    rng = np.random.default_rng(seed)

    if rng.random() < drift_probability:
        return _drift_data(df=source, rng=rng)
    else:
        return source.sample(n=n_samples, random_state=seed)


def load_from_gcs(*, bucket: str, blob_path: str) -> pd.DataFrame:
    """Load Parquet file from GCS bucket.

    Args:
        bucket: GCS bucket name
        blob_path: Path to blob within bucket

    Returns:
        DataFrame with Parquet contents
    """
    client = storage.Client()
    bucket_obj = client.bucket(bucket)
    blob = bucket_obj.blob(blob_path)
    content = blob.download_as_bytes()
    return pd.read_parquet(io.BytesIO(content))


def _drift_data(*, df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Introduce data drift to simulate production distribution shift.

    Args:
        df: Source DataFrame
        rng: Random generator

    Returns:
        DataFrame with drift effects applied
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    effects = rng.choice(
        ["nulls", "out_of_range", "mean_shift", "variance"],
        size=rng.integers(1, 4),
        replace=False,
    )

    for effect in effects:
        match effect:
            case "nulls":
                null_rate = rng.uniform(0.01, 0.05)
                df = df.mask(rng.random(df.shape) < null_rate)
            case "out_of_range":
                for col in rng.choice(numeric_cols, size=min(5, len(numeric_cols)), replace=False):
                    df.loc[rng.random(len(df)) < 0.15, col] *= rng.choice([-10, 10])
            case "mean_shift":
                for col in rng.choice(numeric_cols, size=min(5, len(numeric_cols)), replace=False):
                    df[col] += df[col].std() * rng.uniform(2, 4) * rng.choice([-1, 1])
            case "variance":
                col = rng.choice(numeric_cols)
                df[col] *= rng.uniform(2, 5)

    return df
