"""Configuration for data ETL pipeline using msgspec."""

import msgspec

__all__ = ["DataETLConfig"]


class DataETLConfig(msgspec.Struct):
    """Configuration for data ETL pipeline.

    Mandatory fields must be specified in config.yaml.
    """

    source_path: str
    raw_table_id: str
    n_samples: int
    drift_probability: float
    gcs_bucket: str
    seed: int | None = None  # For synthetic data generation
    if_exists: str = "append"  # BigQuery write behavior
