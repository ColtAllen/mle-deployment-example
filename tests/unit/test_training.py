"""Tests for src/training modules."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from catboost import Pool

from src.training.config_train import CatBoostConfig, TrainingConfig
from src.training.train import (
    calculate_business_metrics,
    extract_model_metrics,
    extract_model_params,
    fit_model,
    gcs_upload,
    kfold_cv,
    load_training_data,
    preprocess_training_data,
    write_model_uri,
)


@pytest.mark.unit
class TestCatBoostConfig:
    """Tests for CatBoostConfig msgspec Struct."""

    def test_to_dict(self):
        """Convert config to CatBoost parameter dict."""
        config = CatBoostConfig(
            loss_function="MultiClass",
            eval_metric="Accuracy",
            early_stopping_rounds=20,
            langevin=True,
            auto_class_weights="Balanced",
            random_seed=42,
        )
        params = config.to_dict()

        assert params["loss_function"] == "MultiClass"
        assert params["eval_metric"] == "Accuracy"
        assert params["early_stopping_rounds"] == 20
        assert params["langevin"] is True
        assert params["auto_class_weights"] == "Balanced"
        assert params["random_seed"] == 42

    def test_defaults(self):
        """Verify default values."""
        config = CatBoostConfig(
            loss_function="MultiClass",
            eval_metric="Accuracy",
            early_stopping_rounds=20,
            langevin=False,
            auto_class_weights=None,
        )

        assert config.random_seed is None
        assert config.verbose is False
        assert config.allow_writing_files is False
        assert config.task_type == "CPU"
        assert config.thread_count is None
        assert config.auto_class_weights is None


@pytest.mark.unit
class TestTrainingConfig:
    """Tests for TrainingConfig msgspec Struct."""

    def test_defaults(self):
        """Verify default values."""
        config = TrainingConfig(
            target_classes={0: "a", 1: "b", 2: "c"},
            categorical_features=["c_5"],
            drop_columns=["ID"],
            k_folds_cv=5,
            coerce_params=["class_names"],
            metric_payoff={
                "correct_target": 100,
                "wrong_target": -50,
                "correct_no_target": 0,
                "wrong_no_target": -100,
            },
        )

        assert config.classification_avg == "weighted avg"
        assert config.confusion_normalize == "all"


@pytest.mark.unit
class TestCalculateBusinessMetrics:
    """Tests for calculate_business_metrics function."""

    def test_perfect_predictions(self):
        """All correct predictions yields positive profit."""
        y_true = np.array([0, 1, 2, 1, 2])
        y_pred = np.array([0, 1, 2, 1, 2])  # All correct
        payoff = {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }

        metrics = calculate_business_metrics(y_true=y_true, y_pred=y_pred, metric_payoff=payoff)

        assert metrics["model_profit"] > 0
        assert metrics["targeting_accuracy"] == 1.0

    def test_all_wrong_predictions(self):
        """All wrong predictions yields negative profit."""
        y_true = np.array([0, 1, 2])
        y_pred = np.array([1, 2, 0])  # All wrong
        payoff = {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }

        metrics = calculate_business_metrics(y_true=y_true, y_pred=y_pred, metric_payoff=payoff)

        assert metrics["model_profit"] < 0
        assert metrics["targeting_accuracy"] == 0.0

    @pytest.mark.parametrize(
        "y_true,y_pred,expected_positive",
        [
            ([0, 1, 2], [0, 1, 2], True),  # All correct
            ([0, 1, 2], [2, 0, 1], False),  # All wrong
        ],
    )
    def test_profit_sign(self, y_true, y_pred, expected_positive):
        """Test profit sign based on prediction quality."""
        payoff = {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }

        metrics = calculate_business_metrics(
            y_true=np.array(y_true), y_pred=np.array(y_pred), metric_payoff=payoff
        )

        if expected_positive:
            assert metrics["model_profit"] >= 0
        else:
            assert metrics["model_profit"] < 0

    def test_profit_lift_calculation(self):
        """Profit lift is ratio of model to baseline."""
        # Include class 0 so baseline profit is non-zero
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])  # Perfect
        payoff = {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }

        metrics = calculate_business_metrics(y_true=y_true, y_pred=y_pred, metric_payoff=payoff)

        assert "profit_lift" in metrics
        assert "baseline_profit" in metrics
        # Perfect predictions should outperform random baseline
        # Note: baseline can be negative (random guessing with neither class gets -100 penalties)
        assert metrics["model_profit"] > metrics["baseline_profit"]

    def test_targeting_accuracy(self):
        """Targeting accuracy only considers non-zero classes."""
        y_true = np.array([0, 0, 1, 2])  # 2 neither, 2 profitable
        y_pred = np.array([0, 0, 1, 1])  # neither correct, 1 target correct, 1 wrong
        payoff = {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }

        metrics = calculate_business_metrics(y_true=y_true, y_pred=y_pred, metric_payoff=payoff)

        # 1 out of 2 profitable campaigns predicted correctly
        assert metrics["targeting_accuracy"] == 0.5


@pytest.mark.unit
class TestLoadTrainingData:
    """Tests for load_training_data function."""

    def test_load_success(self):
        """Load features and targets from BigQuery."""
        mock_client = MagicMock()

        features_df = pd.DataFrame({"ID": [1, 2, 3], "feature1": [1.0, 2.0, 3.0]})
        targets_df = pd.DataFrame({"ID": [1, 2, 3], "target": [0, 1, 2]})

        mock_client.load.side_effect = [features_df, targets_df]

        features, target = load_training_data(
            bq_client=mock_client,
            feature_table_id="features",
            target_table_id="targets",
            target_column="target",
        )

        assert len(features) == 3
        assert len(target) == 3
        assert list(target) == [0, 1, 2]

    def test_id_mismatch_raises_error(self):
        """Raise ValueError when IDs don't match."""
        mock_client = MagicMock()

        features_df = pd.DataFrame({"ID": [1, 2, 3], "feature1": [1.0, 2.0, 3.0]})
        targets_df = pd.DataFrame({"ID": [1, 2, 4], "target": [0, 1, 2]})  # ID 4 != 3

        mock_client.load.side_effect = [features_df, targets_df]

        with pytest.raises(ValueError, match="ID columns do not match"):
            load_training_data(
                bq_client=mock_client,
                feature_table_id="features",
                target_table_id="targets",
                target_column="target",
            )


@pytest.mark.unit
class TestPreprocessTrainingData:
    """Tests for preprocess_training_data function."""

    def test_returns_pool(self):
        """Return CatBoost Pool object."""
        features = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        target = pd.Series([0, 1, 2])

        pool = preprocess_training_data(
            features=features,
            target=target,
            categorical_features=[],
            drop_columns=[],
        )

        assert isinstance(pool, Pool)

    def test_drops_columns(self):
        """Drop specified columns."""
        features = pd.DataFrame(
            {"ID": [1, 2, 3], "LOAD_TIMESTAMP": ["a", "b", "c"], "feature": [1.0, 2.0, 3.0]}
        )
        target = pd.Series([0, 1, 2])

        pool = preprocess_training_data(
            features=features,
            target=target,
            categorical_features=[],
            drop_columns=["ID", "LOAD_TIMESTAMP"],
        )

        assert isinstance(pool, Pool)
        # Pool should only have "feature" column
        assert pool.get_features().shape[1] == 1

    def test_handles_categorical_features(self):
        """Filter categorical features to those present."""
        features = pd.DataFrame({"a": [1, 2, 3], "c_5": [0, 1, 2]})
        target = pd.Series([0, 1, 2])

        pool = preprocess_training_data(
            features=features,
            target=target,
            categorical_features=["c_5", "c_6"],  # c_6 not in data
            drop_columns=[],
        )

        assert isinstance(pool, Pool)


@pytest.mark.unit
class TestKfoldCV:
    """Tests for kfold_cv function."""

    def test_returns_median_iterations(self, sample_features_df, sample_targets_df, tmp_path):
        """Return median iterations from CV."""
        # Use subset of real fixture data
        features = sample_features_df.drop(
            columns=["ID", "LOAD_TIMESTAMP", "row_modified", "modification_type"]
        ).head(50)
        target = sample_targets_df["target"].head(50)

        cat_features = ["c_5", "c_6", "c_7", "c_8", "c_24"]
        cat_indices = [i for i, col in enumerate(features.columns) if col in cat_features]

        pool = Pool(features, target, cat_features=cat_indices)

        model_config = {
            "iterations": 10,
            "loss_function": "MultiClass",
            "early_stopping_rounds": 5,
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
            "train_dir": str(tmp_path),
        }

        iterations = kfold_cv(pool=pool, model_config=model_config, k_folds_cv=3)

        assert isinstance(iterations, int)
        assert iterations > 0
        assert iterations <= 10


@pytest.mark.unit
class TestFitModel:
    """Tests for fit_model function."""

    def test_returns_trained_model(self, sample_features_df, sample_targets_df, tmp_path):
        """Return trained CatBoost model."""
        features = sample_features_df.drop(
            columns=["ID", "LOAD_TIMESTAMP", "row_modified", "modification_type"]
        ).head(50)
        target = sample_targets_df["target"].head(50)

        cat_features = ["c_5", "c_6", "c_7", "c_8", "c_24"]
        cat_indices = [i for i, col in enumerate(features.columns) if col in cat_features]

        pool = Pool(features, target, cat_features=cat_indices)

        model_config = {
            "iterations": 10,
            "loss_function": "MultiClass",
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
            "train_dir": str(tmp_path),
        }

        model = fit_model(pool=pool, model_config=model_config, iterations=5)

        assert model is not None
        assert model.tree_count_ == 5


@pytest.mark.unit
class TestGcsUpload:
    """Tests for gcs_upload function."""

    def test_uploads_to_latest_and_archive(self, tmp_path):
        """Upload to both latest/ and archive/ paths."""
        mock_gcs = MagicMock()
        mock_gcs.upload_file.return_value = "gs://bucket/path"

        # Create temp file
        test_file = tmp_path / "model.cbm"
        test_file.write_text("model content")

        result = gcs_upload(
            gcs_client=mock_gcs,
            gcs_path="catboost",
            local_file_path=str(test_file),
            run_time="20240101-120000",
        )

        # Should call upload_file twice and return latest URI
        assert result == "gs://bucket/path"
        assert mock_gcs.upload_file.call_count == 2

        calls = mock_gcs.upload_file.call_args_list
        assert "catboost/latest/model.cbm" in str(calls[0])
        assert "catboost/archive/20240101-120000/model.cbm" in str(calls[1])


@pytest.mark.unit
class TestExtractModelParams:
    """Tests for extract_model_params function."""

    def test_coerce_params(self):
        """Coerce specified parameters to strings for VertexAI logging."""
        mock_model = MagicMock()
        # Use side_effect to return a fresh dict each call (function modifies it)
        mock_model.get_all_params.side_effect = lambda: {
            "iterations": 100,
            "loss_function": "MultiClass",
            "class_names": [0, 1, 2],
            "combinations_ctr": ["some", "value"],
        }

        params, labels = extract_model_params(
            model=mock_model, coerce_params=["combinations_ctr", "class_names"]
        )

        assert "iterations" in params
        assert params["iterations"] == 100
        # coerce_params converts list values to strings
        assert params["combinations_ctr"] == "['some', 'value']"
        assert params["class_names"] == "[0, 1, 2]"
        # labels extracted separately from class_names
        assert labels == ["0", "1", "2"]


@pytest.mark.unit
class TestExtractModelMetrics:
    """Tests for extract_model_metrics function."""

    def test_returns_metrics_dict(self):
        """Return metrics dict and confusion matrix."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        profit_metrics = {
            "model_profit": 100.0,
            "baseline_profit": 50.0,
            "profit_lift": 2.0,
            "targeting_accuracy": 1.0,
        }

        metrics, cm = extract_model_metrics(
            y_true=y_true,
            y_pred=y_pred,
            profit_metrics=profit_metrics,
            classification_avg="weighted avg",
            confusion_normalize="all",
        )

        assert "accuracy" in metrics
        assert "model_profit" in metrics
        assert metrics["accuracy"] == 1.0
        assert isinstance(cm, list)


@pytest.mark.unit
class TestWriteModelUri:
    """Tests for write_model_uri function."""

    def test_uploads_uri_string(self):
        """Upload model URI as string content."""
        mock_gcs = MagicMock()
        mock_gcs.upload_string.return_value = "gs://bucket/models/latest_uri.txt"

        uri = write_model_uri(
            gcs_client=mock_gcs,
            uri_path="models/latest_uri.txt",
            model_uri="gs://bucket/catboost/latest/model.cbm",
        )

        mock_gcs.upload_string.assert_called_once_with(
            content="gs://bucket/catboost/latest/model.cbm", blob_path="models/latest_uri.txt"
        )
        assert uri == "gs://bucket/models/latest_uri.txt"
