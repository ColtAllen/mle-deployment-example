"""Training functions for CatBoost model."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoost, Pool, cv
from google.cloud import storage
from loguru import logger
from sklearn.metrics import classification_report, confusion_matrix

# shap has numba dependency that doesn't support Python 3.13+
try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("shap not available (numba incompatible with Python 3.13+)")

from src.data_etl import BigQueryClient

__all__ = [
    "SHAP_AVAILABLE",
    "calculate_profit_metrics",
    "extract_model_metrics",
    "extract_model_params",
    "fit_model",
    "gcs_upload",
    "kfold_cv",
    "load_training_data",
    "preprocess_training_data",
    "shap_plot",
    "write_model_uri",
]


def calculate_profit_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_payoff: dict[str, int] | None = None,
) -> dict[str, float]:
    """Calculate business profit metrics vs uniform random baseline.

    Args:
        y_true: True target values
        y_pred: Predicted target values
        metric_payoff: Optional dict with payoff values. Keys:
            - correct_target: Reward for correctly predicting group 1 or 2
            - wrong_target: Penalty for predicting wrong group (1 vs 2)
            - correct_no_target: Reward for correctly predicting neither (0)
            - wrong_no_target: Penalty for targeting when neither was profitable

    Returns:
        Dict with profit metrics (all Python floats):
        - model_profit: Total profit from model predictions
        - baseline_profit: Expected profit from random guessing
        - profit_lift: Ratio of model to baseline profit
        - targeting_accuracy: Accuracy on profitable campaigns only
    """
    if metric_payoff is None:
        metric_payoff = {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    neither_mask = y_true == 0
    correct_mask = y_true == y_pred

    profit = np.where(
        neither_mask,
        np.where(
            y_pred == 0,
            metric_payoff["correct_no_target"],
            metric_payoff["wrong_no_target"],
        ),
        np.where(
            correct_mask,
            metric_payoff["correct_target"],
            np.where(
                y_pred == 0,
                metric_payoff["correct_no_target"],
                metric_payoff["wrong_target"],
            ),
        ),
    )

    model_profit = profit.sum()

    # Baseline: uniform random (1/3 each class)
    baseline_per_sample = np.where(
        neither_mask,
        (1 / 3) * metric_payoff["correct_no_target"] + (2 / 3) * metric_payoff["wrong_no_target"],
        (1 / 3) * metric_payoff["correct_target"]
        + (1 / 3) * metric_payoff["correct_no_target"]
        + (1 / 3) * metric_payoff["wrong_target"],
    )
    baseline_profit = baseline_per_sample.sum()

    profit_lift = float(model_profit / baseline_profit) if baseline_profit != 0 else 0.0

    # Targeting accuracy on profitable campaigns only
    profitable_mask = y_true != 0
    targeting_accuracy = (
        float((y_true[profitable_mask] == y_pred[profitable_mask]).mean())
        if profitable_mask.sum() > 0
        else 0.0
    )

    return {
        "model_profit": float(model_profit),
        "baseline_profit": float(baseline_profit),
        "profit_lift": float(profit_lift),
        "targeting_accuracy": float(targeting_accuracy),
    }


def load_training_data(
    *,
    bq_client: BigQueryClient,
    feature_table_id: str,
    target_table_id: str,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate training data from BigQuery.

    Args:
        bq_client: BigQueryClient instance
        feature_table_id: Feature table ID
        target_table_id: Target table ID
        target_column: Name of target column

    Returns:
        Tuple of (features DataFrame, target Series)

    Raises:
        ValueError: If row counts don't match or IDs don't align
    """
    try:
        features = bq_client.load(table_id=feature_table_id)
        targets_df = bq_client.load(table_id=target_table_id)

        # Sort by ID
        features = features.sort_values("ID").reset_index(drop=True)
        targets_df = targets_df.sort_values("ID").reset_index(drop=True)

        # Validate ID row count and alignment
        if not features["ID"].equals(targets_df["ID"]):
            raise ValueError("ID columns do not match between features and targets")

        target = targets_df[target_column]
        logger.info(f"Loaded {len(features)} rows from BigQuery (validated)")

        return features, target

    except Exception as e:
        logger.error(f"Error loading data from BigQuery: {e}")
        raise


def preprocess_training_data(
    *,
    features: pd.DataFrame,
    target: pd.Series,
    categorical_features: list[str],
    drop_columns: list[str],
) -> Pool:
    """Preprocess training data into CatBoost Pool.

    Args:
        features: Feature DataFrame
        target: Target Series
        categorical_features: List of categorical feature names
        drop_columns: Columns to drop from features

    Returns:
        CatBoost Pool object
    """
    features = features.drop(columns=drop_columns, errors="ignore").copy()

    # Filter categorical features to only those present in data
    cat_features = [c for c in categorical_features if c in features.columns]

    return Pool(features, target, cat_features=cat_features)


def kfold_cv(
    *,
    pool: Pool,
    model_config: dict,
    k_folds_cv: int,
) -> int:
    """Perform k-fold cross-validation and return averaged optimal iteration count.

    Args:
        pool: CatBoost Pool with training data
        model_config: Model hyperparameters
        k_folds_cv: Number of CV folds

    Returns:
        Averaged optimal iteration count (median across folds)
    """
    config = model_config.copy()

    _, models = cv(
        pool=pool,
        params=config,
        fold_count=k_folds_cv,
        return_models=True,  # required to extract tree counts
    )

    # Take median iteration count across folds to prevent overfitting
    n_trees_per_fold = [model.tree_count_ for model in models]
    med_iterations = int(np.floor(np.median(n_trees_per_fold)))

    logger.info(f"CV iterations per fold: {n_trees_per_fold}")
    logger.info(f"Averaged optimal iterations: {med_iterations}")

    return med_iterations


def fit_model(
    *,
    pool: Pool,
    model_config: dict,
    iterations: int,
) -> CatBoost:
    """Fit model to training data.

    Args:
        pool: CatBoost Pool with training data
        model_config: Model hyperparameters
        iterations: Override iteration count (from K-fold median)

    Returns:
        Trained CatBoost model
    """
    config = model_config.copy()

    # Because prod model is being fit to full dataset, iterations needed to prevent overfitting
    config["iterations"] = iterations

    model = CatBoost(config)
    model.fit(pool)

    logger.info(f"Model trained with {model.tree_count_} trees")
    return model


def gcs_upload(
    *,
    client: storage.Client,
    bucket_name: str,
    gcs_path: str,
    local_file_path: str,
    run_time: str,
) -> str:
    """Upload file to GCS with latest/ and archive/ pattern.

    Uploads to both:
    - gs://bucket/{gcs_path}/latest/{filename}
    - gs://bucket/{gcs_path}/archive/{run_time}/{filename}

    Args:
        client: GCS storage client
        bucket_name: Target GCS bucket name
        gcs_path: Base path within bucket (e.g., "catboost" or "plots")
        local_file_path: Path to local file to upload
        run_time: Timestamp string for archive path

    Returns:
        GCS URI of the latest file (gs://bucket/{gcs_path}/latest/{filename})
    """
    filename = Path(local_file_path).name
    bucket = client.bucket(bucket_name)

    # Upload to latest/
    latest_path = f"{gcs_path}/latest/{filename}"
    latest_blob = bucket.blob(latest_path)
    latest_blob.upload_from_filename(local_file_path)

    # Upload to archive/
    archive_path = f"{gcs_path}/archive/{run_time}/{filename}"
    archive_blob = bucket.blob(archive_path)
    archive_blob.upload_from_filename(local_file_path)

    latest_uri = f"gs://{bucket_name}/{latest_path}"
    logger.info(f"Uploaded {filename} to {latest_uri}")
    logger.info(f"Archived to gs://{bucket_name}/{archive_path}")

    return latest_uri


def shap_plot(
    *,
    model: CatBoost,
    features: pd.DataFrame,
    n_bars: int,
) -> plt.Figure:
    """Generate SHAP feature importance bar plot.

    Args:
        model: Trained CatBoost model
        features: Feature DataFrame (will be sampled if > 1000 rows)
        n_bars: Number of top features to display

    Returns:
        Matplotlib Figure object

    Raises:
        ImportError: If shap is not available (Python 3.13+ incompatibility)
    """
    if not SHAP_AVAILABLE:
        raise ImportError(
            "shap is not available. "
            "This is due to numba incompatibility with Python 3.13+. "
            "Set generate_shap_plot=false in config to skip SHAP plots."
        )

    # Hardcoded parameters per requirements
    n_sample = 1000
    rng = 42

    # Sample features if larger than n_sample
    if len(features) > n_sample:
        x_sample = features.sample(n=n_sample, random_state=rng)
    else:
        x_sample = features

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_sample)

    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        x_sample,
        plot_type="bar",
        show=False,
        max_display=n_bars,
    )
    plt.title("SHAP Feature Importance")
    plt.tight_layout()

    return fig


def extract_model_params(
    *,
    model: CatBoost,
    exclude_params: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Extract loggable parameters from CatBoost model.

    Args:
        model: Trained CatBoost model
        exclude_params: List of parameter names to exclude from logging

    Returns:
        Tuple of (params dict, labels list as strings)
    """
    params = model.get_all_params()

    # Remove excluded parameters
    for param in exclude_params:
        params.pop(param, None)

    # Extract class labels
    class_names = model.get_all_params().get("class_names", [])
    labels = [str(label) for label in class_names]

    return params, labels


def extract_model_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    profit_metrics: dict[str, float],
    classification_avg: str,
    confusion_normalize: str,
) -> tuple[dict[str, float], list[list[float]]]:
    """Extract classification metrics for logging.

    Args:
        y_true: True target values
        y_pred: Predicted target values
        profit_metrics: Pre-calculated profit metrics dict
        classification_avg: Averaging type for classification_report
                           ("weighted avg", "macro avg", etc.)
        confusion_normalize: Normalization for confusion matrix
                            ("all", "true", "pred", or "None" for no normalization)

    Returns:
        Tuple of (all_metrics dict with Python floats, confusion_matrix as nested list)
    """
    # Get classification report as dict
    cls_report = classification_report(y_true, y_pred, output_dict=True)

    # Extract averaged metrics
    avg_metrics = cls_report.get(classification_avg, {})

    # Build confusion matrix
    normalize = confusion_normalize if confusion_normalize != "None" else None
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    cm_list = cm.tolist()

    # Combine all metrics
    all_metrics: dict[str, float] = {
        "accuracy": float(cls_report["accuracy"]),
        "model_profit": float(profit_metrics["model_profit"]),
        "baseline_profit": float(profit_metrics["baseline_profit"]),
        "profit_lift": float(profit_metrics["profit_lift"]),
        "targeting_accuracy": float(profit_metrics["targeting_accuracy"]),
    }

    # Add averaged classification metrics
    for key, value in avg_metrics.items():
        if isinstance(value, (int, float)):
            all_metrics[key] = float(value)

    return all_metrics, cm_list


def write_model_uri(
    *,
    client: storage.Client,
    bucket_name: str,
    uri_path: str,
    model_uri: str,
) -> str:
    """Write model GCS URI to metadata file for serving discovery.

    Args:
        client: GCS storage client
        bucket_name: Target GCS bucket name
        uri_path: Path within bucket for URI file (e.g., "models/latest_uri.txt")
        model_uri: The model GCS URI to write

    Returns:
        GCS URI of the metadata file
    """
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(uri_path)
    blob.upload_from_string(model_uri, content_type="text/plain")

    metadata_uri = f"gs://{bucket_name}/{uri_path}"
    logger.info(f"Model URI written to {metadata_uri}")

    return metadata_uri
