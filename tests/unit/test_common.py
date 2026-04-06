"""Tests for src/common modules."""

import argparse
import tempfile
from unittest.mock import MagicMock, patch

import msgspec
import pytest

from src.common.cli_utils import add_struct_to_parser, apply_settings_overrides
from src.common.config import load_config
from src.common.gcs import GCSClient


@pytest.mark.unit
class TestGCSClient:
    """Tests for GCSClient."""

    @pytest.mark.parametrize(
        "uri,expected_bucket,expected_path",
        [
            ("gs://bucket/file.txt", "bucket", "file.txt"),
            ("gs://my-bucket/a/b/c", "my-bucket", "a/b/c"),
            ("gs://bucket/", "bucket", ""),
            ("gs://bucket", "bucket", ""),
        ],
    )
    def test_parse_uri_valid(self, uri: str, expected_bucket: str, expected_path: str):
        """Parse valid gs:// URIs correctly."""
        bucket, path = GCSClient.parse_uri(uri)
        assert bucket == expected_bucket
        assert path == expected_path

    @pytest.mark.parametrize(
        "invalid_uri",
        [
            "s3://bucket/file.txt",
            "https://bucket/file.txt",
            "bucket/file.txt",
            "/local/path",
        ],
    )
    def test_parse_uri_invalid(self, invalid_uri: str):
        """Raise ValueError for non-gs:// URIs."""
        with pytest.raises(ValueError, match="Invalid GCS URI"):
            GCSClient.parse_uri(invalid_uri)

    def test_build_uri(self):
        """Build gs:// URI from blob path."""
        with patch("google.cloud.storage.Client"):
            client = GCSClient(bucket="test-bucket")
            uri = client.build_uri("path/to/file.txt")
            assert uri == "gs://test-bucket/path/to/file.txt"

    def test_download_bytes(self):
        """Download blob as bytes."""
        with patch("google.cloud.storage.Client") as mock_storage:
            mock_bucket = MagicMock()
            mock_blob = MagicMock()
            mock_storage.return_value.bucket.return_value = mock_bucket
            mock_bucket.blob.return_value = mock_blob
            mock_blob.download_as_bytes.return_value = b"test content"

            client = GCSClient(bucket="test-bucket")
            content = client.download_bytes(blob_path="test.txt")

            assert content == b"test content"
            mock_bucket.blob.assert_called_with("test.txt")
            mock_blob.download_as_bytes.assert_called_once()

    def test_download_file(self):
        """Download blob to local file."""
        with patch("google.cloud.storage.Client") as mock_storage:
            mock_bucket = MagicMock()
            mock_blob = MagicMock()
            mock_storage.return_value.bucket.return_value = mock_bucket
            mock_bucket.blob.return_value = mock_blob

            client = GCSClient(bucket="test-bucket")
            client.download_file(blob_path="test.txt", local_path="/tmp/test.txt")

            mock_bucket.blob.assert_called_with("test.txt")
            mock_blob.download_to_filename.assert_called_with("/tmp/test.txt")

    def test_upload_file(self):
        """Upload file and return URI."""
        with patch("google.cloud.storage.Client") as mock_storage:
            mock_bucket = MagicMock()
            mock_blob = MagicMock()
            mock_storage.return_value.bucket.return_value = mock_bucket
            mock_bucket.blob.return_value = mock_blob

            client = GCSClient(bucket="test-bucket")
            uri = client.upload_file(local_path="/tmp/test.txt", blob_path="uploads/test.txt")

            assert uri == "gs://test-bucket/uploads/test.txt"
            mock_bucket.blob.assert_called_with("uploads/test.txt")
            mock_blob.upload_from_filename.assert_called_with("/tmp/test.txt")

    def test_upload_string(self):
        """Upload string content."""
        with patch("google.cloud.storage.Client") as mock_storage:
            mock_bucket = MagicMock()
            mock_blob = MagicMock()
            mock_storage.return_value.bucket.return_value = mock_bucket
            mock_bucket.blob.return_value = mock_blob

            client = GCSClient(bucket="test-bucket")
            uri = client.upload_string(content="hello world", blob_path="data.txt")

            assert uri == "gs://test-bucket/data.txt"
            mock_blob.upload_from_string.assert_called_with(
                "hello world", content_type="text/plain"
            )

    def test_from_uri(self):
        """Create client from full URI."""
        with patch("google.cloud.storage.Client"):
            client, blob_path = GCSClient.from_uri("gs://my-bucket/path/to/file.txt")

            assert client.bucket_name == "my-bucket"
            assert blob_path == "path/to/file.txt"

    def test_properties(self):
        """Test client and bucket_name properties."""
        with patch("google.cloud.storage.Client") as mock_storage:
            mock_client = MagicMock()
            mock_storage.return_value = mock_client

            client = GCSClient(bucket="test-bucket")

            assert client.client == mock_client
            assert client.bucket_name == "test-bucket"


@pytest.mark.unit
class TestConfig:
    """Tests for configuration loading."""

    def test_load_config_success(self, test_settings):
        """Load valid YAML config."""
        assert test_settings.env == "test"
        assert test_settings.gcp.project_id == "test-project"

    def test_load_config_not_found(self):
        """Raise FileNotFoundError for missing config."""
        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config("nonexistent.yaml")

    def test_load_config_invalid_missing_fields(self):
        """Raise ValidationError for config missing required fields."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            # Valid YAML but missing required Settings fields
            f.write("env: test\n")
            f.flush()

            with pytest.raises(msgspec.ValidationError):
                load_config(f.name)

    def test_settings_is_local(self, test_settings):
        """Test is_local property."""
        assert test_settings.is_local is False  # env is "test" not "local"

    def test_settings_is_production(self, test_settings):
        """Test is_production property."""
        assert test_settings.is_production is False  # env is "test" not "prod"

    def test_get_bq_table_id(self, test_settings):
        """Build fully qualified BigQuery table ID."""
        table_id = test_settings.get_bq_table_id("my_dataset", "my_table")
        assert table_id == "test-project.my_dataset.my_table"


@pytest.mark.unit
class TestCLIUtils:
    """Tests for CLI utilities."""

    def test_add_struct_to_parser(self):
        """Add struct fields to argparse."""
        from src.data_etl.config_etl import DataETLConfig

        parser = argparse.ArgumentParser()
        add_struct_to_parser(parser, DataETLConfig)

        # Parse with one of the expected args
        args = parser.parse_args(["--n-samples", "500"])
        assert args.n_samples == "500"

    def test_add_struct_bool_field(self):
        """Handle bool fields with BooleanOptionalAction."""
        from src.training.config_train import CatBoostConfig

        parser = argparse.ArgumentParser()
        add_struct_to_parser(parser, CatBoostConfig)

        # Bool fields should use BooleanOptionalAction
        args = parser.parse_args(["--verbose"])
        assert args.verbose is True

        args = parser.parse_args(["--no-verbose"])
        assert args.verbose is False

    def test_apply_settings_overrides_gcp(self, test_settings):
        """Override GCP fields."""
        args = argparse.Namespace(
            project_id="override-project",
            dataset_id="override-dataset",
            config="test_config.yaml",
        )

        overridden = apply_settings_overrides(test_settings, args)

        assert overridden.gcp.project_id == "override-project"
        assert overridden.gcp.dataset_id == "override-dataset"
        # Original unchanged
        assert test_settings.gcp.project_id == "test-project"

    def test_apply_settings_overrides_etl(self, test_settings):
        """Override DataETL fields."""
        args = argparse.Namespace(
            n_samples=2000,
            drift_probability=0.5,
            config="test_config.yaml",
        )

        overridden = apply_settings_overrides(test_settings, args)

        assert overridden.data_etl.n_samples == 2000
        assert overridden.data_etl.drift_probability == 0.5

    def test_apply_settings_overrides_training(self, test_settings):
        """Override Training fields."""
        args = argparse.Namespace(
            k_folds_cv=10,
            config="test_config.yaml",
        )

        overridden = apply_settings_overrides(test_settings, args)

        assert overridden.training.k_folds_cv == 10

    def test_apply_settings_overrides_none_values(self, test_settings):
        """Ignore None values in args."""
        args = argparse.Namespace(
            project_id=None,
            n_samples=None,
            config="test_config.yaml",
        )

        overridden = apply_settings_overrides(test_settings, args)

        # Should remain unchanged
        assert overridden.gcp.project_id == test_settings.gcp.project_id
        assert overridden.data_etl.n_samples == test_settings.data_etl.n_samples
