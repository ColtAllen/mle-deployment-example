"""Environment-based configuration for the ML pipeline.

Uses pydantic-settings for environment variable loading and validation.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Environment variables can be prefixed with APP_ for namespacing.
    Example: APP_GCP_PROJECT=my-project
    """

    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Environment
    env: Literal["local", "dev", "prod"] = Field(
        default="local",
        description="Deployment environment",
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode",
    )

    # GCP Configuration
    gcp_project: str = Field(
        default="customer-profitability",
        description="GCP project ID",
    )
    gcp_region: str = Field(
        default="europe-west3",
        description="GCP region for resources",
    )

    # BigQuery Configuration
    bq_dataset_raw: str = Field(
        default="raw",
        description="BigQuery dataset for raw data",
    )
    bq_dataset_staging: str = Field(
        default="staging",
        description="BigQuery dataset for staging models",
    )
    bq_dataset_marts: str = Field(
        default="marts",
        description="BigQuery dataset for mart models",
    )
    bq_table_customer_groups: str = Field(
        default="customer_groups",
        description="BigQuery table for customer groups data",
    )

    # GCS Configuration
    gcs_bucket_models: str = Field(
        default="",
        description="GCS bucket for model artifacts (auto-generated if empty)",
    )
    gcs_bucket_data: str = Field(
        default="",
        description="GCS bucket for data files (auto-generated if empty)",
    )

    # Vertex AI Model Registry
    vertex_ai_model_id: str = Field(
        default="",
        description="Vertex AI Model ID",
    )
    vertex_ai_model_version: str = Field(
        default="",
        description="Vertex AI Model version (empty for default)",
    )

    # API Configuration
    api_host: str = Field(
        default="0.0.0.0",
        description="API host to bind to",
    )
    api_port: int = Field(
        default=8000,
        description="API port to bind to",
    )
    api_key: str = Field(
        default="",
        description="API key for authentication (empty = no auth in local)",
    )

    # MLflow Configuration (local development)
    mlflow_tracking_uri: str = Field(
        default="./mlruns",
        description="MLflow tracking URI (local path or remote server)",
    )
    mlflow_experiment_name: str = Field(
        default="customer-profitability",
        description="MLflow experiment name",
    )

    # Logging Configuration
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging level",
    )
    log_format: Literal["json", "console"] = Field(
        default="console",
        description="Logging format (json for production, console for dev)",
    )

    @property
    def gcs_models_bucket(self) -> str:
        """Get the GCS bucket for models, with fallback to auto-generated name."""
        if self.gcs_bucket_models:
            return self.gcs_bucket_models
        return f"{self.gcp_project}-models-{self.env}"

    @property
    def gcs_data_bucket(self) -> str:
        """Get the GCS bucket for data, with fallback to auto-generated name."""
        if self.gcs_bucket_data:
            return self.gcs_bucket_data
        return f"{self.gcp_project}-data-{self.env}"

    @property
    def is_local(self) -> bool:
        """Check if running in local environment."""
        return self.env == "local"

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.env == "prod"

    @property
    def vertex_ai_model_resource(self) -> str:
        """Get full Vertex AI model resource name."""
        if not self.vertex_ai_model_id:
            raise ValueError("vertex_ai_model_id must be set")
        return f"projects/{self.gcp_project}/locations/{self.gcp_region}/models/{self.vertex_ai_model_id}"

    def get_bq_table_id(self, dataset: str, table: str) -> str:
        """Get fully qualified BigQuery table ID."""
        return f"{self.gcp_project}.{dataset}.{table}"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance.

    Uses lru_cache to ensure settings are only loaded once.
    """
    return Settings()


# Convenience function for dependency injection
def get_config() -> Settings:
    """Get settings instance (for dependency injection)."""
    return get_settings()
