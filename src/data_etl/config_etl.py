"""Configuration for data ETL pipeline using msgspec."""

import msgspec

__all__ = ["DataETLConfig"]


class DataETLConfig(msgspec.Struct):
    """Configuration for data ETL pipeline.

    Mandatory fields must be specified in config.yaml.
    """

    source_path: str
    n_samples: int
    gcs_bucket: str | None = None  # Operational - None means local file
    seed: int | None = None  # Operational - None means random
