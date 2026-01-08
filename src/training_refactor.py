"""Pseudocode for training module refactoring."""

import catboost
from catboost import Pool, CatBoost, cv
import pandas as pd
from loguru import logger
from evidently.model_profile import Profile

# TODO Add BigQuery (or GCS) code and close connection
def load_training_data(
    bq_client: bigquery.Client,
    project_id: str,
    feature_table_id: str,
    target_table_id: str,
    target_column: str = "target",
    ) -> tuple[pd.Series, pd.DataFrame]:
    """Load preprocessed features and target data from BigQuery and join for training.
    Args:
        bq_client: BigQuery client.
        project_id: Project ID.
        feature_table_id: Feature table ID.
        target_table_id: Target table ID.
    Returns:
        Tuple of target series and feature dataframe.
    """
    features = pd.read_csv(f"../data/processed/{feature_table_id}.csv")
    target = pd.read_csv(f"../data/processed/{target_table_id}.csv")[target_column].copy()
    # TODO: Join on primary key and log row counts as sanity check
    return target, features


def preprocess_training_data(
    target: pd.Series,
    features: pd.DataFrame,
    categorical_features: list[str] = ['c_5','c_6', 'c_7', 'c_8','c_24'],
    drop_columns: list[str] | None = None,
    ) -> catboost.Pool:
    """Preprocess training data.
    This function drops unnecessary columns and loads into a Pool object.

    Args:
        categorical_features: List of categorical features.
        drop_columns: List of columns to drop.
    Returns:
        Pool object.
    """
    features = features.drop(columns=drop_columns).copy()
    target = target.drop(columns=drop_columns).copy()

    cv_dataset = Pool(features, target, cat_features=categorical_features)


def monitor_data_drift(raw_data: pd.DataFrame):
    """Monitor data drift with EvidentlyAI."""
    pass

# TODO: Add iteration averaging logic and return with scores 
def k_fold_cross_validation(pool: catboost.Pool, model_config: dict):
    """Perform k-fold cross-validation."""
    model_config = {
        "loss_function": "MultiClass",
        "verbose": False,
        "early_stopping_rounds": 20,
        "eval_metric": "Accuracy",
    }

    scores = cv(pool,
        model_config,
        fold_count=5,
        plot=False,
        return_models=False,
    )
    return scores


def fit_model(pool: catboost.Pool, model_config: dict):
    """Fit model to full training dataset for production."""
    final_model = CatBoost(
        **model_config,
        random_seed=42,
        loss_function= "MultiClass",
        verbose=False,
        early_stopping_rounds = 20,
        eval_metric= "Accuracy",
    )

    final_model.fit(
        pool,
        use_best_model=True,  # Use iteration with best validation score
        early_stopping_rounds=50  # Stop if no improvement for 50 rounds
    )
    return final_model


def monitor_model_drift():
    """Check for concept drift with EvidentlyAI."""
    pass


if __name__ == "__main__":
    raw_data = load_training_data(bq_client, project_id, feature_table_id, target_table_id)
    preprocessed_data = preprocess_training_data(raw_data, categorical_features, drop_columns)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    # signature = infer_signature(preprocessed_data, target_data)   # may not be supported if logging model file as an artifact

    with mlflow.start_run() as parent_run:
        scores = k_fold_cross_validation(preprocessed_data, model_config)
        model = fit_model(preprocessed_data, model_config)
        # mlflow.catboost.log_model(model, "model", signature=signature)
        mlflow.log_params(model_config)
        mlflow.log_metrics(scores)
        # TODO: Also log plots?
        mlflow.log_artifacts(model)

        # TODO: This is used in model serving
        y_pred = final_model.predict(X_test,prediction_type='Class')

        mlflow.end_run()