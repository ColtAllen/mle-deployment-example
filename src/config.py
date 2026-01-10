"""Application configuration using msgspec.

Loads configuration from config.yaml file.
"""

from functools import lru_cache
from pathlib import Path

import msgspec

from src.data_etl.config import DataETLConfig
from src.training.config import CatBoostConfig, TrainingConfig


class GCPConfig(msgspec.Struct):
    """GCP resource configuration."""

    project_id: str = "colt-allen-code-challenge"
    region: str = "europe-west3"
    dataset_id: str = "bq_code_challenge"
    feature_table_id: str = "mart_features"
    target_table_id: str = "mart_targets"


class VertexAIConfig(msgspec.Struct):
    """Vertex AI experiment configuration."""

    experiment_name: str = "code-challenge-catboost"
    experiment_description: str = ""
    staging_bucket: str = ""
    model_id: str = ""


class Settings(msgspec.Struct):
    """Application settings loaded from config.yaml."""

    env: str = "local"
    gcp: GCPConfig = msgspec.field(default_factory=lambda: GCPConfig())
    training: TrainingConfig = msgspec.field(default_factory=lambda: TrainingConfig())
    catboost: CatBoostConfig = msgspec.field(default_factory=lambda: CatBoostConfig())
    vertex_ai: VertexAIConfig = msgspec.field(default_factory=lambda: VertexAIConfig())
    data_etl: DataETLConfig = msgspec.field(default_factory=lambda: DataETLConfig())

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
    """
    config_path = Path(path)
    if not config_path.exists():
        return Settings()

    with config_path.open("rb") as f:
        return msgspec.yaml.decode(f.read(), type=Settings)


def get_config() -> Settings:
    """Get cached settings instance."""
    return load_config()


def get_settings() -> Settings:
    """Alias for get_config (backwards compatibility)."""
    return get_config()
