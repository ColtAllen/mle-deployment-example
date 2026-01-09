"""Configuration for data ETL pipeline using msgspec."""

import msgspec


class DataETLConfig(msgspec.Struct):
    """Configuration for data ETL pipeline."""

    source_path: str = "data/raw/customerGroups.csv"
    n_samples: int = 1000
    seed: int | None = None
