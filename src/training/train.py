"""Training functions for CatBoost model."""

import numpy as np
import pandas as pd
from catboost import CatBoost, Pool, cv
from google.cloud import bigquery
from loguru import logger


def calculate_profit_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate business profit metrics vs uniform random baseline.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Dict with profit metrics:
        - model_profit: Total profit from model predictions
        - baseline_profit: Expected profit from random guessing
        - profit_lift: Ratio of model to baseline profit
        - targeting_accuracy: Accuracy on profitable campaigns only
    """
    payoffs = {
        "correct_target": 100,
        "wrong_target": -50,
        "neither_targeted": -100,
        "neither_skipped": 0,
    }

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    neither_mask = y_true == 0
    correct_mask = y_true == y_pred

    profit = np.where(
        neither_mask,
        np.where(y_pred == 0, payoffs["neither_skipped"], payoffs["neither_targeted"]),
        np.where(
            correct_mask,
            payoffs["correct_target"],
            np.where(y_pred == 0, payoffs["neither_skipped"], payoffs["wrong_target"]),
        ),
    )

    model_profit = profit.sum()

    # Baseline: uniform random (1/3 each class)
    baseline_per_sample = np.where(
        neither_mask,
        (1 / 3) * payoffs["neither_skipped"] + (2 / 3) * payoffs["neither_targeted"],
        (1 / 3) * payoffs["correct_target"]
        + (1 / 3) * payoffs["neither_skipped"]
        + (1 / 3) * payoffs["wrong_target"],
    )
    baseline_profit = baseline_per_sample.sum()

    profit_lift = model_profit / baseline_profit if baseline_profit != 0 else 0

    # Targeting accuracy on profitable campaigns only
    profitable_mask = y_true != 0
    targeting_accuracy = (
        (y_true[profitable_mask] == y_pred[profitable_mask]).mean()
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
    bq_client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    feature_table_id: str,
    target_table_id: str,
    target_column: str = "target",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate training data from BigQuery.

    Args:
        bq_client: BigQuery client
        project_id: GCP project ID
        dataset_id: BigQuery dataset ID
        feature_table_id: Feature table ID
        target_table_id: Target table ID
        target_column: Name of target column

    Returns:
        Tuple of (features DataFrame, target Series)

    Raises:
        ValueError: If row counts don't match or IDs don't align
    """
    try:
        dataset_ref = bigquery.DatasetReference(project_id, dataset_id)
        feature_table_ref = bigquery.TableReference(dataset_ref, feature_table_id)
        target_table_ref = bigquery.TableReference(dataset_ref, target_table_id)

        features = bq_client.list_rows(feature_table_ref).to_dataframe()
        targets_df = bq_client.list_rows(target_table_ref).to_dataframe()

        # Sort by ID and validate alignment
        features = features.sort_values("ID").reset_index(drop=True)
        targets_df = targets_df.sort_values("ID").reset_index(drop=True)

        if len(features) != len(targets_df):
            raise ValueError(
                f"Row count mismatch: features={len(features)}, targets={len(targets_df)}"
            )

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


def k_fold_cross_validation(
    *,
    pool: Pool,
    model_config: dict,
    k_folds_cv: int,
) -> tuple[pd.DataFrame, int]:
    """Perform k-fold cross-validation and return averaged optimal iteration count.

    Args:
        pool: CatBoost Pool with training data
        model_config: Model hyperparameters
        k_folds_cv: Number of CV folds

    Returns:
        Tuple of (CV scores DataFrame, averaged optimal iteration count)
    """
    config = model_config.copy()

    scores, models = cv(
        pool=pool,
        params=config,
        fold_count=k_folds_cv,
        logging_level="Silent",
    )

    # Take median iteration count across folds to prevent overfitting
    n_trees_per_fold = [model.tree_count_ for model in models]
    med_iterations = int(np.floor(np.median(n_trees_per_fold)))

    logger.info(f"CV iterations per fold: {n_trees_per_fold}")
    logger.info(f"Averaged optimal iterations: {med_iterations}")

    return scores, med_iterations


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
