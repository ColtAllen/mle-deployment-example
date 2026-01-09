"""Data loading and writing utilities."""

from typing import Any

__all__ = [
    "generate_data",
    "load_from_bigquery",
    "load_from_csv",
    "write_to_bigquery",
]


def __getattr__(name: str) -> Any:
    """Lazy import heavy modules to avoid circular imports."""
    if name in ("generate_data", "load_from_bigquery", "load_from_csv", "write_to_bigquery"):
        from src.data_etl import bigquery

        return getattr(bigquery, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
