"""Integration tests for data ETL pipeline."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


@pytest.mark.integration
class TestDataETLMain:
    """Integration tests for data_etl/main.py."""

    @pytest.fixture
    def mock_bq_client(self):
        """Create mock BigQuery client."""
        mock = MagicMock()
        mock.get_row_count.return_value = 0
        return mock

    @pytest.fixture
    def mock_data(self):
        """Create sample data for testing."""
        return pd.DataFrame(
            {
                "g1_1": [1.0, 2.0, 3.0],
                "g2_1": [4.0, 5.0, 6.0],
                "c_1": [7.0, 8.0, 9.0],
                "target": [0, 1, 2],
            }
        )

    def test_main_empty_table_loads_original(self, mock_bq_client, mock_data):
        """Load original data when BQ table is empty."""
        with (
            patch("src.data_etl.main.parse_args") as mock_parse,
            patch("src.data_etl.main.load_config") as mock_config,
            patch("src.data_etl.main.apply_settings_overrides") as mock_override,
            patch("src.data_etl.main.BigQueryClient") as mock_bq_class,
            patch("src.data_etl.main.load_from_gcs") as mock_load_gcs,
        ):
            # Setup args
            mock_args = MagicMock()
            mock_args.config = "config.yaml"
            mock_parse.return_value = mock_args

            # Setup settings
            mock_settings = MagicMock()
            mock_settings.gcp.project_id = "test-project"
            mock_settings.gcp.dataset_id = "test-dataset"
            mock_settings.data_etl.raw_table_id = "test_raw"
            mock_settings.data_etl.source_path = "raw.parquet"
            mock_settings.data_etl.gcs_bucket = "test-bucket"
            mock_settings.data_etl.n_samples = 100
            mock_settings.data_etl.seed = 42
            mock_settings.data_etl.drift_probability = 0.0
            mock_settings.data_etl.if_exists = "append"
            mock_config.return_value = mock_settings
            mock_override.return_value = mock_settings

            # Setup BQ client - empty table
            mock_bq_class.return_value = mock_bq_client
            mock_bq_client.get_row_count.return_value = 0

            # Setup GCS load
            mock_load_gcs.return_value = mock_data

            from src.data_etl.main import main

            result = main()

            assert result == 0
            mock_load_gcs.assert_called_once_with(
                bucket="test-bucket",
                blob_path="raw.parquet",
            )
            mock_bq_client.write.assert_called_once()

    def test_main_with_data_generates_synthetic(self, mock_bq_client, mock_data):
        """Generate synthetic data when table has rows."""
        with (
            patch("src.data_etl.main.parse_args") as mock_parse,
            patch("src.data_etl.main.load_config") as mock_config,
            patch("src.data_etl.main.apply_settings_overrides") as mock_override,
            patch("src.data_etl.main.BigQueryClient") as mock_bq_class,
            patch("src.data_etl.main.generate_data") as mock_generate,
        ):
            # Setup args
            mock_args = MagicMock()
            mock_args.config = "config.yaml"
            mock_parse.return_value = mock_args

            # Setup settings
            mock_settings = MagicMock()
            mock_settings.gcp.project_id = "test-project"
            mock_settings.gcp.dataset_id = "test-dataset"
            mock_settings.data_etl.raw_table_id = "test_raw"
            mock_settings.data_etl.source_path = "raw.parquet"
            mock_settings.data_etl.gcs_bucket = "test-bucket"
            mock_settings.data_etl.n_samples = 100
            mock_settings.data_etl.seed = 42
            mock_settings.data_etl.drift_probability = 0.3
            mock_settings.data_etl.if_exists = "append"
            mock_config.return_value = mock_settings
            mock_override.return_value = mock_settings

            # Setup BQ client - has data
            mock_bq_class.return_value = mock_bq_client
            mock_bq_client.get_row_count.return_value = 1000

            # Setup data generation
            mock_generate.return_value = mock_data

            from src.data_etl.main import main

            result = main()

            assert result == 0
            mock_generate.assert_called_once_with(
                source_path="raw.parquet",
                n_samples=100,
                gcs_bucket="test-bucket",
                seed=42,
                drift_probability=0.3,
            )
            mock_bq_client.write.assert_called_once()

    def test_main_writes_correct_params(self, mock_bq_client, mock_data):
        """Verify write is called with correct parameters."""
        with (
            patch("src.data_etl.main.parse_args") as mock_parse,
            patch("src.data_etl.main.load_config") as mock_config,
            patch("src.data_etl.main.apply_settings_overrides") as mock_override,
            patch("src.data_etl.main.BigQueryClient") as mock_bq_class,
            patch("src.data_etl.main.load_from_gcs") as mock_load_gcs,
        ):
            # Setup args
            mock_args = MagicMock()
            mock_args.config = "config.yaml"
            mock_parse.return_value = mock_args

            # Setup settings
            mock_settings = MagicMock()
            mock_settings.gcp.project_id = "test-project"
            mock_settings.gcp.dataset_id = "test-dataset"
            mock_settings.data_etl.raw_table_id = "test_raw"
            mock_settings.data_etl.source_path = "raw.parquet"
            mock_settings.data_etl.gcs_bucket = "test-bucket"
            mock_settings.data_etl.n_samples = 100
            mock_settings.data_etl.seed = 42
            mock_settings.data_etl.drift_probability = 0.0
            mock_settings.data_etl.if_exists = "replace"
            mock_config.return_value = mock_settings
            mock_override.return_value = mock_settings

            # Setup mocks
            mock_bq_class.return_value = mock_bq_client
            mock_bq_client.get_row_count.return_value = 0
            mock_load_gcs.return_value = mock_data

            from src.data_etl.main import main

            main()

            # Verify write call
            write_call = mock_bq_client.write.call_args
            assert write_call.kwargs["table_id"] == "test_raw"
            assert write_call.kwargs["if_exists"] == "replace"
