"""Unit tests for data module."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data_etl.bigquery import (
    generate_data,
    load_from_bigquery,
    load_from_csv,
    write_to_bigquery,
)


class TestGenerateData:
    """Tests for generate_data function."""

    def test_generate_data_returns_dataframe(self) -> None:
        """Test that generate_data returns a DataFrame."""
        with patch("src.data_etl.bigquery.pd.read_csv") as mock_read:
            # Create mock source data
            mock_df = pd.DataFrame(
                {
                    "g1_1": [1.0, 2.0, 3.0],
                    "g2_1": [4.0, 5.0, 6.0],
                    "target": [0, 1, 2],
                }
            )
            mock_read.return_value = mock_df

            result = generate_data(n_samples=10, seed=42)

            assert isinstance(result, pd.DataFrame)
            assert len(result) == 10

    def test_generate_data_reproducible_with_seed(self) -> None:
        """Test that data generation is reproducible with same seed."""
        with patch("src.data_etl.bigquery.pd.read_csv") as mock_read:
            mock_df = pd.DataFrame(
                {
                    "g1_1": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "g2_1": [6.0, 7.0, 8.0, 9.0, 10.0],
                    "target": [0, 1, 2, 0, 1],
                }
            )
            mock_read.return_value = mock_df

            result1 = generate_data(n_samples=5, seed=42)
            result2 = generate_data(n_samples=5, seed=42)

            pd.testing.assert_frame_equal(result1, result2)

    def test_generate_data_different_with_different_seeds(self) -> None:
        """Test that different seeds produce different data."""
        with patch("src.data_etl.bigquery.pd.read_csv") as mock_read:
            mock_df = pd.DataFrame(
                {
                    "g1_1": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "g2_1": [6.0, 7.0, 8.0, 9.0, 10.0],
                    "target": [0, 1, 2, 0, 1],
                }
            )
            mock_read.return_value = mock_df

            result1 = generate_data(n_samples=5, seed=42)
            result2 = generate_data(n_samples=5, seed=123)

            # Data should be different (at least one value)
            assert not result1.equals(result2)


class TestLoadFromCsv:
    """Tests for load_from_csv function."""

    def test_load_from_csv_returns_tuple(self) -> None:
        """Test that load_from_csv returns features and target."""
        features_df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        targets_df = pd.DataFrame({"target": [0, 1, 2]})

        with patch("src.data_etl.bigquery.pd.read_csv") as mock_read:
            mock_read.side_effect = [features_df, targets_df]

            features, target = load_from_csv(
                "features.csv",
                "targets.csv",
                target_column="target",
            )

            assert isinstance(features, pd.DataFrame)
            assert isinstance(target, pd.Series)
            assert len(features) == 3
            assert len(target) == 3


class TestLoadFromBigQuery:
    """Tests for load_from_bigquery function."""

    def test_load_from_bigquery_with_client(self) -> None:
        """Test loading from BigQuery with provided client."""
        mock_client = MagicMock()
        mock_row_iterator = MagicMock()
        expected_df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        mock_client.list_rows.return_value = mock_row_iterator
        mock_row_iterator.to_dataframe.return_value = expected_df

        result = load_from_bigquery(
            project_id="test-project",
            dataset_id="test-dataset",
            table_id="test-table",
            client=mock_client,
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        mock_client.list_rows.assert_called_once()

    def test_load_from_bigquery_creates_client(self) -> None:
        """Test that client is created if not provided."""
        mock_row_iterator = MagicMock()
        expected_df = pd.DataFrame({"a": [1, 2]})
        mock_row_iterator.to_dataframe.return_value = expected_df

        with patch("src.data_etl.bigquery.bigquery.Client") as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client
            mock_client.list_rows.return_value = mock_row_iterator

            result = load_from_bigquery(
                project_id="test-project",
                dataset_id="test-dataset",
                table_id="test-table",
            )

            mock_client_class.assert_called_once_with(project="test-project")
            assert len(result) == 2


class TestWriteToBigQuery:
    """Tests for write_to_bigquery function."""

    def test_write_to_bigquery_with_client(self) -> None:
        """Test writing to BigQuery with provided client."""
        mock_client = MagicMock()
        mock_client.insert_rows_json.return_value = []  # No errors

        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        write_to_bigquery(
            df=df,
            project_id="test-project",
            dataset_id="test-dataset",
            table_id="test-table",
            client=mock_client,
        )

        mock_client.insert_rows_json.assert_called_once()

    def test_write_to_bigquery_invalid_if_exists(self) -> None:
        """Test that invalid if_exists raises ValueError."""
        df = pd.DataFrame({"a": [1]})

        with pytest.raises(ValueError, match="if_exists must be one of"):
            write_to_bigquery(
                df=df,
                project_id="test-project",
                dataset_id="test-dataset",
                table_id="test-table",
                if_exists="invalid",
            )

    def test_write_to_bigquery_handles_errors(self) -> None:
        """Test that BQ errors are properly raised."""
        mock_client = MagicMock()
        mock_client.insert_rows_json.return_value = [{"error": "test error"}]

        df = pd.DataFrame({"a": [1]})

        with pytest.raises(Exception, match="BigQuery insert errors"):
            write_to_bigquery(
                df=df,
                project_id="test-project",
                dataset_id="test-dataset",
                table_id="test-table",
                client=mock_client,
            )

    def test_write_to_bigquery_creates_client(self) -> None:
        """Test that client is created if not provided."""
        with patch("src.data_etl.bigquery.bigquery.Client") as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client
            mock_client.insert_rows_json.return_value = []

            df = pd.DataFrame({"a": [1]})

            write_to_bigquery(
                df=df,
                project_id="test-project",
                dataset_id="test-dataset",
                table_id="test-table",
            )

            mock_client_class.assert_called_once_with(project="test-project")
