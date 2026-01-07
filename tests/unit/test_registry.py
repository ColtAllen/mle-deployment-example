"""Unit tests for model registry."""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.common.exceptions import ModelNotFoundError
from src.common.schemas import ModelMetadata
from src.training.registry import ModelRegistry


class TestModelRegistry:
    """Tests for ModelRegistry class."""

    @pytest.fixture
    def mock_storage_client(self) -> MagicMock:
        """Create mock GCS storage client."""
        with patch("src.training.registry.storage.Client") as mock:
            yield mock

    @pytest.fixture
    def sample_metadata(self) -> ModelMetadata:
        """Create sample model metadata."""
        return ModelMetadata(
            version="v20240101120000",
            created_at=datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
            accuracy=0.59,
            profit_lift=6.32,
            profitable_targeting_accuracy=0.77,
            training_rows=5000,
            test_rows=1324,
            model_path="gs://test-bucket/models/v20240101120000/model.cbm",
            metadata_path="gs://test-bucket/models/v20240101120000/metadata.json",
        )

    @pytest.fixture
    def mock_registry(self, mock_storage_client: MagicMock) -> ModelRegistry:
        """Create registry with mocked GCS."""
        mock_bucket = MagicMock()
        mock_storage_client.return_value.bucket.return_value = mock_bucket

        registry = ModelRegistry(bucket_name="test-bucket")
        registry._client = mock_storage_client.return_value
        registry._bucket = mock_bucket

        return registry

    def test_init_default_bucket(self, mock_storage_client: MagicMock) -> None:
        """Test registry initialization with default bucket."""
        registry = ModelRegistry()
        assert "models" in registry.bucket_name

    def test_init_custom_bucket(self, mock_storage_client: MagicMock) -> None:
        """Test registry initialization with custom bucket."""
        registry = ModelRegistry(bucket_name="custom-bucket")
        assert registry.bucket_name == "custom-bucket"

    def test_get_latest_version_empty(self, mock_registry: ModelRegistry) -> None:
        """Test getting latest version when registry is empty."""
        # Mock empty registry
        mock_blob = MagicMock()
        mock_blob.exists.return_value = False
        mock_registry.bucket.blob.return_value = mock_blob

        result = mock_registry.get_latest_version()
        assert result is None

    def test_get_latest_version(self, mock_registry: ModelRegistry) -> None:
        """Test getting latest version."""
        # Mock registry with versions
        mock_blob = MagicMock()
        mock_blob.exists.return_value = True
        mock_blob.download_as_text.return_value = json.dumps({
            "versions": ["v1", "v2"],
            "latest_version": "v2"
        })
        mock_registry.bucket.blob.return_value = mock_blob

        result = mock_registry.get_latest_version()
        assert result == "v2"

    def test_list_versions(self, mock_registry: ModelRegistry) -> None:
        """Test listing all versions."""
        mock_blob = MagicMock()
        mock_blob.exists.return_value = True
        mock_blob.download_as_text.return_value = json.dumps({
            "versions": ["v1", "v2", "v3"],
            "latest_version": "v3"
        })
        mock_registry.bucket.blob.return_value = mock_blob

        versions = mock_registry.list_versions()
        assert versions == ["v1", "v2", "v3"]

    def test_list_versions_empty(self, mock_registry: ModelRegistry) -> None:
        """Test listing versions when registry is empty."""
        mock_blob = MagicMock()
        mock_blob.exists.return_value = False
        mock_registry.bucket.blob.return_value = mock_blob

        versions = mock_registry.list_versions()
        assert versions == []

    def test_get_model_path(self, mock_registry: ModelRegistry) -> None:
        """Test getting model path for specific version."""
        # Mock model exists
        mock_blob = MagicMock()
        mock_blob.exists.return_value = True
        mock_registry.bucket.blob.return_value = mock_blob

        path = mock_registry.get_model_path("v1")
        assert "v1" in path
        assert "model.cbm" in path

    def test_get_model_path_not_found(self, mock_registry: ModelRegistry) -> None:
        """Test getting model path for non-existent version."""
        mock_blob = MagicMock()
        mock_blob.exists.return_value = False
        mock_registry.bucket.blob.return_value = mock_blob

        with pytest.raises(ModelNotFoundError):
            mock_registry.get_model_path("nonexistent")

    def test_get_model_path_latest(self, mock_registry: ModelRegistry) -> None:
        """Test getting model path for latest version."""
        # Mock registry.json
        registry_blob = MagicMock()
        registry_blob.exists.return_value = True
        registry_blob.download_as_text.return_value = json.dumps({
            "versions": ["v1", "v2"],
            "latest_version": "v2"
        })

        # Mock model blob
        model_blob = MagicMock()
        model_blob.exists.return_value = True

        def get_blob(name: str) -> MagicMock:
            if name == "registry.json":
                return registry_blob
            return model_blob

        mock_registry.bucket.blob.side_effect = get_blob

        path = mock_registry.get_model_path()  # No version = latest
        assert "v2" in path

    def test_get_metadata(
        self, mock_registry: ModelRegistry, sample_metadata: ModelMetadata
    ) -> None:
        """Test getting model metadata."""
        # Mock metadata blob
        mock_blob = MagicMock()
        mock_blob.exists.return_value = True
        mock_blob.download_as_text.return_value = json.dumps({
            "version": sample_metadata.version,
            "created_at": sample_metadata.created_at.isoformat(),
            "accuracy": sample_metadata.accuracy,
            "profit_lift": sample_metadata.profit_lift,
            "profitable_targeting_accuracy": sample_metadata.profitable_targeting_accuracy,
            "training_rows": sample_metadata.training_rows,
            "test_rows": sample_metadata.test_rows,
            "model_path": sample_metadata.model_path,
            "metadata_path": sample_metadata.metadata_path,
            "features": sample_metadata.features,
        })
        mock_registry.bucket.blob.return_value = mock_blob

        metadata = mock_registry.get_metadata(sample_metadata.version)

        assert metadata.version == sample_metadata.version
        assert metadata.accuracy == sample_metadata.accuracy
        assert len(metadata.features) == 67

    def test_get_metadata_not_found(self, mock_registry: ModelRegistry) -> None:
        """Test getting metadata for non-existent version."""
        mock_blob = MagicMock()
        mock_blob.exists.return_value = False
        mock_registry.bucket.blob.return_value = mock_blob

        with pytest.raises(ModelNotFoundError):
            mock_registry.get_metadata("nonexistent")

    def test_register_model(
        self, mock_registry: ModelRegistry, sample_metadata: ModelMetadata
    ) -> None:
        """Test model registration."""
        # Create temp model file
        with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as f:
            f.write(b"fake model content")
            model_path = f.name

        # Mock registry blob
        registry_blob = MagicMock()
        registry_blob.exists.return_value = True
        registry_blob.download_as_text.return_value = json.dumps({
            "versions": [],
            "latest_version": None
        })

        upload_blob = MagicMock()

        def get_blob(name: str) -> MagicMock:
            if name == "registry.json":
                return registry_blob
            return upload_blob

        mock_registry.bucket.blob.side_effect = get_blob

        # Register model
        gcs_path = mock_registry.register_model(model_path, sample_metadata)

        assert sample_metadata.version in gcs_path
        assert upload_blob.upload_from_filename.called or upload_blob.upload_from_string.called

        # Cleanup
        Path(model_path).unlink()

    def test_download_model(self, mock_registry: ModelRegistry) -> None:
        """Test model download."""
        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = Path(tmpdir) / "downloaded_model.cbm"

            mock_blob = MagicMock()
            mock_blob.exists.return_value = True
            mock_registry.bucket.blob.return_value = mock_blob

            result_path = mock_registry.download_model("v1", local_path)

            assert mock_blob.download_to_filename.called
            assert str(local_path) == result_path

    def test_download_model_not_found(self, mock_registry: ModelRegistry) -> None:
        """Test downloading non-existent model."""
        mock_blob = MagicMock()
        mock_blob.exists.return_value = False
        mock_registry.bucket.blob.return_value = mock_blob

        with pytest.raises(ModelNotFoundError):
            mock_registry.download_model("nonexistent")

    def test_delete_version(self, mock_registry: ModelRegistry) -> None:
        """Test deleting a model version."""
        # Mock registry blob
        registry_blob = MagicMock()
        registry_blob.exists.return_value = True
        registry_blob.download_as_text.return_value = json.dumps({
            "versions": ["v1", "v2"],
            "latest_version": "v2"
        })

        # Mock list_blobs
        model_blob = MagicMock()
        report_blob = MagicMock()
        mock_registry.bucket.list_blobs.return_value = [model_blob, report_blob]

        def get_blob(name: str) -> MagicMock:
            if name == "registry.json":
                return registry_blob
            return MagicMock()

        mock_registry.bucket.blob.side_effect = get_blob

        # Delete version
        mock_registry.delete_version("v1")

        # Verify blobs were deleted
        assert model_blob.delete.called
        assert report_blob.delete.called

    def test_metadata_to_dict(
        self, mock_registry: ModelRegistry, sample_metadata: ModelMetadata
    ) -> None:
        """Test metadata conversion to dict."""
        result = mock_registry._metadata_to_dict(sample_metadata)

        assert result["version"] == sample_metadata.version
        assert "created_at" in result
        assert result["accuracy"] == sample_metadata.accuracy
        assert len(result["features"]) == 67
