"""GCS-based model registry."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google.cloud import storage
from loguru import logger

from src.common.exceptions import ModelNotFoundError
from src.common.schemas import ModelMetadata
from src.config import Settings


class ModelRegistry:
    """
    GCS-based model registry for storing and versioning models.

    Structure:
        gs://{bucket}/
        ├── models/{version}/
        │   ├── model.cbm
        │   └── metadata.json
        ├── reports/{version}/
        │   ├── data_drift_report.html
        │   └── performance_report.html
        ├── reference/
        │   └── training_reference.parquet
        └── registry.json
    """

    REGISTRY_FILE = "registry.json"
    MODEL_FILE = "model.cbm"
    METADATA_FILE = "metadata.json"

    def __init__(
        self,
        bucket_name: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize registry."""
        self.settings = settings or Settings()
        self.bucket_name = bucket_name or f"{self.settings.gcp_project}-models"
        self._client: storage.Client | None = None
        self._bucket: storage.Bucket | None = None

    @property
    def client(self) -> storage.Client:
        """Lazy-initialize GCS client."""
        if self._client is None:
            self._client = storage.Client(project=self.settings.gcp_project)
        return self._client

    @property
    def bucket(self) -> storage.Bucket:
        """Get storage bucket."""
        if self._bucket is None:
            self._bucket = self.client.bucket(self.bucket_name)
        return self._bucket

    def register_model(
        self,
        model_path: str | Path,
        metadata: ModelMetadata,
        reports: dict[str, str] | None = None,
    ) -> str:
        """
        Register a new model version.

        Args:
            model_path: Local path to model file
            metadata: Model metadata
            reports: Optional dict mapping report names to local file paths

        Returns:
            GCS path to registered model
        """
        version = metadata.version
        logger.info(f"Registering model version: {version}")

        # Upload model file
        model_gcs_path = f"models/{version}/{self.MODEL_FILE}"
        self._upload_file(model_path, model_gcs_path)

        # Upload metadata
        metadata_gcs_path = f"models/{version}/{self.METADATA_FILE}"
        metadata_dict = self._metadata_to_dict(metadata)
        self._upload_json(metadata_dict, metadata_gcs_path)

        # Upload reports if provided
        if reports:
            for report_name, report_path in reports.items():
                report_gcs_path = f"reports/{version}/{report_name}"
                self._upload_file(report_path, report_gcs_path)

        # Update registry
        self._update_registry(metadata)

        full_path = f"gs://{self.bucket_name}/{model_gcs_path}"
        logger.info(f"Model registered at: {full_path}")
        return full_path

    def get_latest_version(self) -> str | None:
        """Get the latest model version."""
        registry = self._get_registry()
        return registry.get("latest_version")

    def get_model_path(self, version: str | None = None) -> str:
        """
        Get GCS path for a model version.

        Args:
            version: Model version (default: latest)

        Returns:
            GCS path to model file
        """
        if version is None:
            version = self.get_latest_version()
            if version is None:
                raise ModelNotFoundError("No models registered")

        model_path = f"gs://{self.bucket_name}/models/{version}/{self.MODEL_FILE}"

        # Verify model exists
        blob = self.bucket.blob(f"models/{version}/{self.MODEL_FILE}")
        if not blob.exists():
            raise ModelNotFoundError(version)

        return model_path

    def get_metadata(self, version: str | None = None) -> ModelMetadata:
        """
        Get metadata for a model version.

        Args:
            version: Model version (default: latest)

        Returns:
            ModelMetadata object
        """
        if version is None:
            version = self.get_latest_version()
            if version is None:
                raise ModelNotFoundError("No models registered")

        metadata_path = f"models/{version}/{self.METADATA_FILE}"
        blob = self.bucket.blob(metadata_path)

        if not blob.exists():
            raise ModelNotFoundError(version)

        content = blob.download_as_text()
        data = json.loads(content)

        # Parse datetime
        data["created_at"] = datetime.fromisoformat(data["created_at"])

        return ModelMetadata(**data)

    def list_versions(self) -> list[str]:
        """List all registered model versions."""
        registry = self._get_registry()
        return registry.get("versions", [])

    def download_model(
        self, version: str | None = None, local_path: str | Path | None = None
    ) -> str:
        """
        Download a model to local filesystem.

        Args:
            version: Model version (default: latest)
            local_path: Local path to save model (default: temp directory)

        Returns:
            Local path to downloaded model
        """
        if version is None:
            version = self.get_latest_version()
            if version is None:
                raise ModelNotFoundError("No models registered")

        if local_path is None:
            local_path = Path(f"/tmp/models/{version}/{self.MODEL_FILE}")

        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)

        blob = self.bucket.blob(f"models/{version}/{self.MODEL_FILE}")
        if not blob.exists():
            raise ModelNotFoundError(version)

        blob.download_to_filename(str(local_path))
        logger.info(f"Downloaded model {version} to {local_path}")

        return str(local_path)

    def delete_version(self, version: str) -> None:
        """Delete a model version."""
        # Delete model files
        prefix = f"models/{version}/"
        blobs = list(self.bucket.list_blobs(prefix=prefix))
        for blob in blobs:
            blob.delete()

        # Delete reports
        prefix = f"reports/{version}/"
        blobs = list(self.bucket.list_blobs(prefix=prefix))
        for blob in blobs:
            blob.delete()

        # Update registry
        registry = self._get_registry()
        if version in registry.get("versions", []):
            registry["versions"].remove(version)
            if registry.get("latest_version") == version:
                registry["latest_version"] = (
                    registry["versions"][-1] if registry["versions"] else None
                )
            self._save_registry(registry)

        logger.info(f"Deleted model version: {version}")

    def _upload_file(self, local_path: str | Path, gcs_path: str) -> None:
        """Upload a file to GCS."""
        blob = self.bucket.blob(gcs_path)
        blob.upload_from_filename(str(local_path))
        logger.debug(f"Uploaded {local_path} to gs://{self.bucket_name}/{gcs_path}")

    def _upload_json(self, data: dict, gcs_path: str) -> None:
        """Upload JSON data to GCS."""
        blob = self.bucket.blob(gcs_path)
        blob.upload_from_string(
            json.dumps(data, indent=2, default=str),
            content_type="application/json",
        )
        logger.debug(f"Uploaded JSON to gs://{self.bucket_name}/{gcs_path}")

    def _get_registry(self) -> dict[str, Any]:
        """Get registry data."""
        blob = self.bucket.blob(self.REGISTRY_FILE)
        if not blob.exists():
            return {"versions": [], "latest_version": None}

        content = blob.download_as_text()
        return json.loads(content)

    def _save_registry(self, registry: dict[str, Any]) -> None:
        """Save registry data."""
        self._upload_json(registry, self.REGISTRY_FILE)

    def _update_registry(self, metadata: ModelMetadata) -> None:
        """Update registry with new model version."""
        registry = self._get_registry()

        if metadata.version not in registry.get("versions", []):
            registry.setdefault("versions", []).append(metadata.version)

        registry["latest_version"] = metadata.version
        registry["updated_at"] = datetime.now(timezone.utc).isoformat()

        self._save_registry(registry)

    def _metadata_to_dict(self, metadata: ModelMetadata) -> dict[str, Any]:
        """Convert ModelMetadata to dict for JSON serialization."""
        data = {
            "version": metadata.version,
            "created_at": metadata.created_at.isoformat(),
            "accuracy": metadata.accuracy,
            "profit_lift": metadata.profit_lift,
            "profitable_targeting_accuracy": metadata.profitable_targeting_accuracy,
            "training_rows": metadata.training_rows,
            "test_rows": metadata.test_rows,
            "model_path": metadata.model_path,
            "metadata_path": metadata.metadata_path,
            "features": metadata.features,
        }
        return data
