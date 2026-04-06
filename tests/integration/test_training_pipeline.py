"""Integration tests for training pipeline."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


@pytest.mark.integration
class TestTrainingMain:
    """Integration tests for training/main.py."""

    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        mock = MagicMock()
        mock.gcp.project_id = "test-project"
        mock.gcp.region = "europe-west3"
        mock.gcp.dataset_id = "test-dataset"
        mock.gcp.feature_table_id = "mart_features"
        mock.gcp.target_table_id = "mart_targets"
        mock.training.categorical_features = ["c_5"]
        mock.training.drop_columns = ["ID", "LOAD_TIMESTAMP"]
        mock.training.k_folds_cv = 3
        mock.training.metric_payoff = {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }
        mock.training.classification_avg = "weighted avg"
        mock.training.confusion_normalize = "all"
        mock.training.coerce_params = ["combinations_ctr"]
        mock.catboost.to_dict.return_value = {
            "iterations": 10,
            "loss_function": "MultiClass",
            "verbose": False,
        }
        mock.vertex_ai.experiment_name = "test-experiment"
        mock.vertex_ai.experiment_description = "Test"
        mock.vertex_ai.staging_bucket = "test-bucket"
        mock.vertex_ai.model_gcs_path = "catboost"
        mock.vertex_ai.model_uri_path = "models/latest_uri.txt"
        return mock

    @pytest.fixture
    def mock_model(self):
        """Create mock trained model."""
        mock = MagicMock()
        mock.tree_count_ = 10
        mock.predict.return_value = np.array([0, 1, 2, 0, 1])
        mock.get_all_params.return_value = {
            "iterations": 10,
            "loss_function": "MultiClass",
            "class_names": [0, 1, 2],
            "combinations_ctr": ["Default"],
        }
        return mock

    def test_main_success(self, mock_settings, mock_model):
        """Full pipeline execution returns 0."""
        features = pd.DataFrame(
            {
                "ID": [1, 2, 3, 4, 5],
                "LOAD_TIMESTAMP": ["t"] * 5,
                "c_5": [0, 1, 0, 1, 0],
                "feature": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        targets = pd.DataFrame(
            {
                "ID": [1, 2, 3, 4, 5],
                "target": [0, 1, 2, 0, 1],
            }
        )

        with (
            patch("src.training.main.parse_args") as mock_parse,
            patch("src.training.main.load_config") as mock_config,
            patch("src.training.main.apply_settings_overrides") as mock_override,
            patch("src.training.main.aiplatform") as mock_vertex,
            patch("src.training.main.BigQueryClient") as mock_bq_class,
            patch("src.training.main.GCSClient") as mock_gcs_class,
            patch("src.training.main.kfold_cv") as mock_cv,
            patch("src.training.main.fit_model") as mock_fit,
        ):
            # Setup args
            mock_args = MagicMock()
            mock_args.config = "config.yaml"
            mock_parse.return_value = mock_args

            mock_config.return_value = mock_settings
            mock_override.return_value = mock_settings

            # Setup BQ client
            mock_bq = MagicMock()
            mock_bq.load.side_effect = [features, targets]
            mock_bq_class.return_value = mock_bq

            # Setup GCS client
            mock_gcs = MagicMock()
            mock_gcs.upload_file.return_value = "gs://bucket/model.cbm"
            mock_gcs.upload_string.return_value = "gs://bucket/uri.txt"
            mock_gcs_class.return_value = mock_gcs

            # Setup CV and training mocks
            mock_cv.return_value = 5
            mock_fit.return_value = mock_model

            # Setup Vertex AI mocks
            mock_run = MagicMock()
            mock_execution = MagicMock()
            mock_vertex.start_run.return_value.__enter__.return_value = mock_run
            mock_vertex.start_execution.return_value.__enter__.return_value = mock_execution
            mock_vertex.Artifact.create.return_value = MagicMock()

            from src.training.main import main

            result = main()

            assert result == 0

    def test_main_initializes_vertex_ai(self, mock_settings, mock_model):
        """Verify Vertex AI is initialized correctly."""
        features = pd.DataFrame(
            {
                "ID": [1, 2, 3],
                "LOAD_TIMESTAMP": ["t"] * 3,
                "c_5": [0, 1, 0],
                "feature": [1.0, 2.0, 3.0],
            }
        )
        targets = pd.DataFrame(
            {
                "ID": [1, 2, 3],
                "target": [0, 1, 2],
            }
        )
        mock_model.predict.return_value = np.array([0, 1, 2])

        with (
            patch("src.training.main.parse_args") as mock_parse,
            patch("src.training.main.load_config") as mock_config,
            patch("src.training.main.apply_settings_overrides") as mock_override,
            patch("src.training.main.aiplatform") as mock_vertex,
            patch("src.training.main.BigQueryClient") as mock_bq_class,
            patch("src.training.main.GCSClient") as mock_gcs_class,
            patch("src.training.main.kfold_cv") as mock_cv,
            patch("src.training.main.fit_model") as mock_fit,
        ):
            mock_args = MagicMock()
            mock_args.config = "config.yaml"
            mock_parse.return_value = mock_args

            mock_config.return_value = mock_settings
            mock_override.return_value = mock_settings

            mock_bq = MagicMock()
            mock_bq.load.side_effect = [features, targets]
            mock_bq_class.return_value = mock_bq

            mock_gcs = MagicMock()
            mock_gcs.upload_file.return_value = "gs://bucket/model.cbm"
            mock_gcs.upload_string.return_value = "gs://bucket/uri.txt"
            mock_gcs_class.return_value = mock_gcs

            mock_cv.return_value = 5
            mock_fit.return_value = mock_model

            mock_run = MagicMock()
            mock_execution = MagicMock()
            mock_vertex.start_run.return_value.__enter__.return_value = mock_run
            mock_vertex.start_execution.return_value.__enter__.return_value = mock_execution
            mock_vertex.Artifact.create.return_value = MagicMock()

            from src.training.main import main

            main()

            mock_vertex.init.assert_called_once_with(
                project="test-project",
                location="europe-west3",
                experiment="test-experiment",
                experiment_description="Test",
                staging_bucket="test-bucket",
                experiment_tensorboard=False,
            )

    def test_main_uploads_model(self, mock_settings, mock_model):
        """Verify model is uploaded to GCS."""
        features = pd.DataFrame(
            {
                "ID": [1, 2, 3],
                "LOAD_TIMESTAMP": ["t"] * 3,
                "c_5": [0, 1, 0],
                "feature": [1.0, 2.0, 3.0],
            }
        )
        targets = pd.DataFrame(
            {
                "ID": [1, 2, 3],
                "target": [0, 1, 2],
            }
        )
        mock_model.predict.return_value = np.array([0, 1, 2])

        with (
            patch("src.training.main.parse_args") as mock_parse,
            patch("src.training.main.load_config") as mock_config,
            patch("src.training.main.apply_settings_overrides") as mock_override,
            patch("src.training.main.aiplatform") as mock_vertex,
            patch("src.training.main.BigQueryClient") as mock_bq_class,
            patch("src.training.main.GCSClient") as mock_gcs_class,
            patch("src.training.main.kfold_cv") as mock_cv,
            patch("src.training.main.fit_model") as mock_fit,
        ):
            mock_args = MagicMock()
            mock_args.config = "config.yaml"
            mock_parse.return_value = mock_args

            mock_config.return_value = mock_settings
            mock_override.return_value = mock_settings

            mock_bq = MagicMock()
            mock_bq.load.side_effect = [features, targets]
            mock_bq_class.return_value = mock_bq

            mock_gcs = MagicMock()
            mock_gcs.upload_file.return_value = "gs://bucket/model.cbm"
            mock_gcs.upload_string.return_value = "gs://bucket/uri.txt"
            mock_gcs_class.return_value = mock_gcs

            mock_cv.return_value = 5
            mock_fit.return_value = mock_model

            mock_run = MagicMock()
            mock_execution = MagicMock()
            mock_vertex.start_run.return_value.__enter__.return_value = mock_run
            mock_vertex.start_execution.return_value.__enter__.return_value = mock_execution
            mock_vertex.Artifact.create.return_value = MagicMock()

            from src.training.main import main

            main()

            assert mock_gcs.upload_file.called
            assert mock_gcs.upload_string.called

    def test_main_logs_metrics(self, mock_settings, mock_model):
        """Verify metrics are logged to Vertex AI."""
        features = pd.DataFrame(
            {
                "ID": [1, 2, 3],
                "LOAD_TIMESTAMP": ["t"] * 3,
                "c_5": [0, 1, 0],
                "feature": [1.0, 2.0, 3.0],
            }
        )
        targets = pd.DataFrame(
            {
                "ID": [1, 2, 3],
                "target": [0, 1, 2],
            }
        )
        mock_model.predict.return_value = np.array([0, 1, 2])

        with (
            patch("src.training.main.parse_args") as mock_parse,
            patch("src.training.main.load_config") as mock_config,
            patch("src.training.main.apply_settings_overrides") as mock_override,
            patch("src.training.main.aiplatform") as mock_vertex,
            patch("src.training.main.BigQueryClient") as mock_bq_class,
            patch("src.training.main.GCSClient") as mock_gcs_class,
            patch("src.training.main.kfold_cv") as mock_cv,
            patch("src.training.main.fit_model") as mock_fit,
        ):
            mock_args = MagicMock()
            mock_args.config = "config.yaml"
            mock_parse.return_value = mock_args

            mock_config.return_value = mock_settings
            mock_override.return_value = mock_settings

            mock_bq = MagicMock()
            mock_bq.load.side_effect = [features, targets]
            mock_bq_class.return_value = mock_bq

            mock_gcs = MagicMock()
            mock_gcs.upload_file.return_value = "gs://bucket/model.cbm"
            mock_gcs.upload_string.return_value = "gs://bucket/uri.txt"
            mock_gcs_class.return_value = mock_gcs

            mock_cv.return_value = 5
            mock_fit.return_value = mock_model

            mock_run = MagicMock()
            mock_execution = MagicMock()
            mock_vertex.start_run.return_value.__enter__.return_value = mock_run
            mock_vertex.start_execution.return_value.__enter__.return_value = mock_execution
            mock_vertex.Artifact.create.return_value = MagicMock()

            from src.training.main import main

            main()

            mock_run.log_params.assert_called_once()
            mock_run.log_metrics.assert_called_once()
            mock_run.log_classification_metrics.assert_called_once()
