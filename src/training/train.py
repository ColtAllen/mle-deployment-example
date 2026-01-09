"""Training functions for CatBoost model."""

import tempfile

import numpy as np
import pandas as pd
from catboost import CatBoost, Pool, cv
from google.cloud import bigquery
from loguru import logger


def load_training_data(
    bq_client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    feature_table_id: str,
    target_table_id: str,
    target_column: str = "target",
    use_dbt: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load preprocessed features and target data from BigQuery or local files.

    Args:
        bq_client: BigQuery client
        project_id: GCP project ID
        dataset_id: BigQuery dataset ID
        feature_table_id: Feature table ID
        target_table_id: Target table ID
        target_column: Name of target column
        use_dbt: If True, load from local CSV files instead of BigQuery

    Returns:
        Tuple of (features DataFrame, target Series)
    """
    if use_dbt:
        features = pd.read_csv(f"data/processed/{feature_table_id}.csv")
        target = pd.read_csv(f"data/processed/{target_table_id}.csv")[target_column].copy()

        logger.info(f"Loaded {len(features)} feature rows, {len(target)} target rows from CSV")
        if len(features) != len(target):
            logger.warning(f"Row count mismatch: features={len(features)}, target={len(target)}")

        return features, target

    try:
        dataset_ref = bigquery.DatasetReference(project_id, dataset_id)
        feature_table_ref = bigquery.TableReference(dataset_ref, feature_table_id)
        target_table_ref = bigquery.TableReference(dataset_ref, target_table_id)

        features = bq_client.list_rows(feature_table_ref).to_dataframe()
        target = bq_client.list_rows(target_table_ref).to_dataframe()[target_column].copy()

        logger.info(f"Loaded {len(features)} feature rows, {len(target)} target rows from BigQuery")
        return features, target

    except Exception as e:
        logger.error(f"Error loading data from BigQuery: {e}")
        raise


def preprocess_training_data(
    features: pd.DataFrame,
    target: pd.Series,
    categorical_features: list[str] | None = None,
    drop_columns: list[str] | None = None,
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
    if categorical_features is None:
        categorical_features = ["c_5", "c_6", "c_7", "c_8", "c_24"]

    features = features.copy()

    if drop_columns:
        features = features.drop(columns=drop_columns, errors="ignore")

    # Convert integer columns to float (except categoricals)
    int_cols = features.select_dtypes(include="int").columns
    convert_to_float = [col for col in int_cols if col not in categorical_features]
    if convert_to_float:
        features[convert_to_float] = features[convert_to_float].astype("float64")

    # Filter categorical features to only those present in data
    cat_features = [c for c in categorical_features if c in features.columns]

    return Pool(features, target, cat_features=cat_features)


def k_fold_cross_validation(
    pool: Pool,
    model_config: dict,
    fold_count: int = 5,
) -> tuple[pd.DataFrame, int]:
    """Perform k-fold cross-validation and return averaged optimal iteration count.

    Args:
        pool: CatBoost Pool with training data
        model_config: Model hyperparameters
        fold_count: Number of CV folds

    Returns:
        Tuple of (CV scores DataFrame, averaged optimal iteration count)
    """
    config = model_config.copy()
    config.setdefault("allow_writing_files", False)
    config.setdefault("train_dir", tempfile.mkdtemp())

    scores, models = cv(
        pool,
        config,
        fold_count=fold_count,
        plot=False,
        return_models=True,
        logging_level="Silent",
    )

    # Average iteration count across folds to prevent overfitting
    n_trees_per_fold = [model.tree_count_ for model in models]
    avg_iterations = int(np.floor(np.mean(n_trees_per_fold)))

    logger.info(f"CV iterations per fold: {n_trees_per_fold}")
    logger.info(f"Averaged optimal iterations: {avg_iterations}")

    return scores, avg_iterations


def fit_model(
    pool: Pool,
    model_config: dict,
    iterations: int | None = None,
) -> CatBoost:
    """Fit model to training data.

    Args:
        pool: CatBoost Pool with training data
        model_config: Model hyperparameters
        iterations: Override iteration count (from CV averaging)

    Returns:
        Trained CatBoost model
    """
    config = model_config.copy()
    config.setdefault("allow_writing_files", False)
    if iterations is not None:
        config["iterations"] = iterations

    model = CatBoost(config)
    model.fit(pool)

    logger.info(f"Model trained with {model.tree_count_} trees")
    return model
