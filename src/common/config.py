"""Application configuration using msgspec.

Loads configuration from config.yaml file.
"""

from functools import lru_cache
from pathlib import Path

import msgspec

from src.data_etl.config_etl import DataETLConfig
from src.training.config_train import CatBoostConfig, TrainingConfig

__all__ = [
    "GCPConfig",
    "ServingConfig",
    "Settings",
    "VertexAIConfig",
    "load_config",
]


class GCPConfig(msgspec.Struct):
    """GCP resource configuration.

    All fields are mandatory - must be specified in config.yaml.
    """

    project_id: str
    region: str
    dataset_id: str
    feature_table_id: str
    target_table_id: str


class VertexAIConfig(msgspec.Struct):
    """Vertex AI experiment configuration."""

    experiment_name: str
    experiment_description: str
    # GCS paths for artifact storage
    staging_bucket: str
    model_uri_path: str
    model_gcs_path: str
    plots_gcs_path: str


class ServingConfig(msgspec.Struct):
    """API serving configuration."""

    prediction_type: str = "Class"
    max_batch_size: int = 100


class Settings(msgspec.Struct):
    """Application settings loaded from config.yaml.

    All nested configs are mandatory - must be fully specified in config.yaml.
    """

    gcp: GCPConfig
    training: TrainingConfig
    catboost: CatBoostConfig
    vertex_ai: VertexAIConfig
    data_etl: DataETLConfig
    serving: ServingConfig = msgspec.field(default_factory=ServingConfig)
    env: str = "local"  # Operational - default to local

    @property
    def is_local(self) -> bool:
        """Check if running in local environment."""
        return self.env == "local"

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.env == "prod"

    def get_bq_table_id(self, dataset: str, table: str) -> str:
        """Get fully qualified BigQuery table ID."""
        return f"{self.gcp.project_id}.{dataset}.{table}"


@lru_cache
def load_config(path: str = "config.yaml") -> Settings:
    """Load config from YAML file.

    Args:
        path: Path to config.yaml file

    Returns:
        Settings instance with loaded configuration

    Raises:
        FileNotFoundError: If config file does not exist
        msgspec.ValidationError: If config is missing required fields
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with config_path.open("rb") as f:
        result: Settings = msgspec.yaml.decode(f.read(), type=Settings)
        return result
