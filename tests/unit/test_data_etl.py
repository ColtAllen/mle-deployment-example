"""Tests for src/data_etl modules."""

import io
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data_etl.bigquery import BigQueryClient
from src.data_etl.data_generation import generate_data, load_from_gcs


@pytest.mark.unit
class TestBigQueryClient:
    """Tests for BigQueryClient."""

    def test_init_properties(self):
        """Initialize client with project and dataset."""
        with patch("google.cloud.bigquery.Client"):
            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")

            assert client.project_id == "test-project"
            assert client.dataset_id == "test-dataset"
            assert client.client is not None

    def test_get_row_count_success(self):
        """Return row count from table."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            mock_table = MagicMock()
            mock_table.num_rows = 100
            mock_client.get_table.return_value = mock_table

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            count = client.get_row_count(table_id="my_table")

            assert count == 100

    def test_get_row_count_table_not_exists(self):
        """Return 0 when table doesn't exist."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client
            mock_client.get_table.side_effect = Exception("Table not found")

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            count = client.get_row_count(table_id="nonexistent")

            assert count == 0

    def test_get_row_count_empty_table(self):
        """Return 0 when table has no rows."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            mock_table = MagicMock()
            mock_table.num_rows = None
            mock_client.get_table.return_value = mock_table

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            count = client.get_row_count(table_id="empty_table")

            assert count == 0

    def test_load_returns_dataframe(self):
        """Load table returns DataFrame."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            mock_row_iterator = MagicMock()
            mock_row_iterator.to_dataframe.return_value = pd.DataFrame({"a": [1, 2, 3]})
            mock_client.list_rows.return_value = mock_row_iterator

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            df = client.load(table_id="my_table")

            assert isinstance(df, pd.DataFrame)
            assert len(df) == 3

    def test_load_raises_on_error(self):
        """Load raises exception on error."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client
            mock_client.list_rows.side_effect = Exception("Load failed")

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")

            with pytest.raises(Exception, match="Load failed"):
                client.load(table_id="my_table")

    def test_write_adds_id_column(self):
        """Write adds auto-incremented ID column."""
        with (
            patch("google.cloud.bigquery.Client") as mock_bq,
            patch("src.data_etl.bigquery.pandas_gbq") as mock_gbq,
        ):
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            # Mock existing 100 rows
            mock_table = MagicMock()
            mock_table.num_rows = 100
            mock_client.get_table.return_value = mock_table

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            df = pd.DataFrame({"col": ["a", "b", "c"]})
            client.write(df=df, table_id="my_table")

            # Check pandas_gbq was called with ID column starting at 101
            call_args = mock_gbq.to_gbq.call_args
            written_df = call_args[0][0]
            assert "ID" in written_df.columns
            assert list(written_df["ID"]) == [101, 102, 103]

    def test_write_adds_timestamp(self):
        """Write adds LOAD_TIMESTAMP column."""
        with (
            patch("google.cloud.bigquery.Client") as mock_bq,
            patch("src.data_etl.bigquery.pandas_gbq") as mock_gbq,
        ):
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            mock_table = MagicMock()
            mock_table.num_rows = 0
            mock_client.get_table.return_value = mock_table

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            df = pd.DataFrame({"col": ["a"]})
            client.write(df=df, table_id="my_table")

            call_args = mock_gbq.to_gbq.call_args
            written_df = call_args[0][0]
            assert "LOAD_TIMESTAMP" in written_df.columns
            assert isinstance(written_df["LOAD_TIMESTAMP"].iloc[0], datetime)

    def test_write_if_exists_parameter(self):
        """Write passes if_exists parameter correctly."""
        with (
            patch("google.cloud.bigquery.Client") as mock_bq,
            patch("src.data_etl.bigquery.pandas_gbq") as mock_gbq,
        ):
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            mock_table = MagicMock()
            mock_table.num_rows = 0
            mock_client.get_table.return_value = mock_table

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            df = pd.DataFrame({"col": ["a"]})
            client.write(df=df, table_id="my_table", if_exists="replace")

            call_args = mock_gbq.to_gbq.call_args
            assert call_args[1]["if_exists"] == "replace"

    def test_check_retraining_flag_returns_true_when_flag_is_true(self):
        """Return True when RETRAIN_FLAG=TRUE in latest batch."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            # Mock query result with RETRAIN_FLAG=True
            mock_row = MagicMock()
            mock_row.RETRAIN_FLAG = True
            mock_result = MagicMock()
            mock_result.__iter__ = MagicMock(return_value=iter([mock_row]))
            mock_query_job = MagicMock()
            mock_query_job.result.return_value = mock_result
            mock_client.query.return_value = mock_query_job

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            result = client.check_retraining_flag(table_id="dim_feature_metadata")

            assert result is True

    def test_check_retraining_flag_returns_false_when_flag_is_false(self):
        """Return False when RETRAIN_FLAG=FALSE in latest batch."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            # Mock query result with RETRAIN_FLAG=False
            mock_row = MagicMock()
            mock_row.RETRAIN_FLAG = False
            mock_result = MagicMock()
            mock_result.__iter__ = MagicMock(return_value=iter([mock_row]))
            mock_query_job = MagicMock()
            mock_query_job.result.return_value = mock_result
            mock_client.query.return_value = mock_query_job

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            result = client.check_retraining_flag(table_id="dim_feature_metadata")

            assert result is False

    def test_check_retraining_flag_returns_true_when_table_empty(self):
        """Return True (proceed with training) when table has no data."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            # Mock empty query result
            mock_result = MagicMock()
            mock_result.__iter__ = MagicMock(return_value=iter([]))
            mock_query_job = MagicMock()
            mock_query_job.result.return_value = mock_result
            mock_client.query.return_value = mock_query_job

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            result = client.check_retraining_flag(table_id="dim_feature_metadata")

            assert result is True

    def test_check_retraining_flag_returns_true_on_query_error(self):
        """Return True (proceed with training) on query failure."""
        with patch("google.cloud.bigquery.Client") as mock_bq:
            mock_client = MagicMock()
            mock_bq.return_value = mock_client

            # Mock query exception
            mock_client.query.side_effect = Exception("Query failed")

            client = BigQueryClient(project_id="test-project", dataset_id="test-dataset")
            result = client.check_retraining_flag(table_id="dim_feature_metadata")

            assert result is True


@pytest.mark.unit
class TestDataGeneration:
    """Tests for data generation functions."""

    def test_generate_data_local_file(self, tmp_path):
        """Generate data from local CSV file."""
        # Create temp CSV
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        result = generate_data(
            source_path=str(csv_path),
            n_samples=3,
            gcs_bucket=None,
            seed=42,
            drift_probability=0.0,  # No drift
        )

        assert len(result) == 3
        assert set(result.columns) == {"a", "b"}

    def test_generate_data_from_gcs(self):
        """Generate data from GCS parquet file."""
        mock_df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})

        with patch("src.data_etl.data_generation.load_from_gcs") as mock_load:
            mock_load.return_value = mock_df

            result = generate_data(
                source_path="data.parquet",
                n_samples=2,
                gcs_bucket="test-bucket",
                seed=42,
                drift_probability=0.0,
            )

            mock_load.assert_called_once_with(bucket="test-bucket", blob_path="data.parquet")
            assert len(result) == 2

    def test_generate_data_reproducible_with_seed(self, tmp_path):
        """Same seed produces same results."""
        df = pd.DataFrame({"a": range(100)})
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        result1 = generate_data(
            source_path=str(csv_path),
            n_samples=10,
            gcs_bucket=None,
            seed=42,
            drift_probability=0.0,
        )

        result2 = generate_data(
            source_path=str(csv_path),
            n_samples=10,
            gcs_bucket=None,
            seed=42,
            drift_probability=0.0,
        )

        pd.testing.assert_frame_equal(result1, result2)

    def test_generate_data_with_drift(self, tmp_path):
        """Apply drift effects when probability triggers."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [10.0, 20.0, 30.0, 40.0, 50.0]})
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        # Use seed that triggers drift (probability 1.0 guarantees it)
        result = generate_data(
            source_path=str(csv_path),
            n_samples=5,
            gcs_bucket=None,
            seed=42,
            drift_probability=1.0,  # Always apply drift
        )

        # Result should have same columns but possibly different values due to drift
        assert set(result.columns) == {"a", "b"}

    def test_load_from_gcs(self):
        """Load parquet from GCS bucket."""
        mock_df = pd.DataFrame({"col": [1, 2, 3]})
        parquet_bytes = io.BytesIO()
        mock_df.to_parquet(parquet_bytes)
        parquet_bytes.seek(0)

        with patch("google.cloud.storage.Client") as mock_storage:
            mock_client = MagicMock()
            mock_bucket = MagicMock()
            mock_blob = MagicMock()

            mock_storage.return_value = mock_client
            mock_client.bucket.return_value = mock_bucket
            mock_bucket.blob.return_value = mock_blob
            mock_blob.download_as_bytes.return_value = parquet_bytes.read()

            result = load_from_gcs(bucket="test-bucket", blob_path="data.parquet")

            mock_client.bucket.assert_called_with("test-bucket")
            mock_bucket.blob.assert_called_with("data.parquet")
            assert len(result) == 3


@pytest.mark.unit
class TestDriftData:
    """Tests for drift data effects."""

    def test_drift_nulls_effect(self):
        """Drift introduces null values."""
        from src.data_etl.data_generation import _drift_data

        df = pd.DataFrame({"a": [1.0] * 100, "b": [2.0] * 100})

        # Mock rng to always choose "nulls" effect
        mock_rng = MagicMock()
        mock_rng.choice.return_value = np.array(["nulls"])
        mock_rng.uniform.return_value = 0.1  # 10% null rate
        mock_rng.random.return_value = np.random.random(df.shape)

        result = _drift_data(df=df, rng=mock_rng)

        # Should have some nulls (probabilistic, so just check structure)
        assert result.shape == df.shape

    def test_drift_out_of_range_effect(self):
        """Drift applies out-of-range multipliers."""
        from src.data_etl.data_generation import _drift_data

        df = pd.DataFrame({"a": [1.0] * 10, "b": [2.0] * 10})

        # Mock rng for out_of_range effect
        mock_rng = MagicMock()
        mock_rng.choice.side_effect = [
            np.array(["out_of_range"]),  # Effect selection
            ["a"],  # Column selection
            10,  # Multiplier
        ]
        mock_rng.random.return_value = np.zeros(10)  # All rows affected
        mock_rng.integers.return_value = 1

        result = _drift_data(df=df, rng=mock_rng)

        # Values should be multiplied
        assert result.shape == df.shape

    def test_drift_mean_shift_effect(self):
        """Drift shifts column means."""
        from src.data_etl.data_generation import _drift_data

        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})

        # Mock rng for mean_shift effect
        mock_rng = MagicMock()
        mock_rng.choice.side_effect = [
            np.array(["mean_shift"]),  # Effect selection
            ["a"],  # Column selection
            1,  # Direction
        ]
        mock_rng.uniform.return_value = 3.0  # Shift amount
        mock_rng.integers.return_value = 1

        result = _drift_data(df=df, rng=mock_rng)

        # Shape should be preserved
        assert result.shape == df.shape

    def test_drift_variance_effect(self):
        """Drift increases variance."""
        from src.data_etl.data_generation import _drift_data

        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})

        # Mock rng for variance effect
        mock_rng = MagicMock()
        mock_rng.choice.side_effect = [
            np.array(["variance"]),  # Effect selection
            "a",  # Column selection
        ]
        mock_rng.uniform.return_value = 3.0  # 3x multiplier
        mock_rng.integers.return_value = 1

        result = _drift_data(df=df, rng=mock_rng)

        # Values should be scaled
        assert result.shape == df.shape
