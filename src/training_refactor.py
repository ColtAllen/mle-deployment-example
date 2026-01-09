"""Pseudocode for training module refactoring."""

import catboost
from catboost import Pool, CatBoost, cv
import pandas as pd
from loguru import logger
from evidently.model_profile import Profile

from google.cloud import bigquery


def load_training_data(
    bq_client: bigquery.Client,
    dataset_id: str,
    project_id: str,
    feature_table_id: str,
    target_table_id: str,
    target_column: str = "target",
    use_dbt: bool = False,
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
    if use_dbt:
        features = pd.read_csv(f"../data/processed/{feature_table_id}.csv")
        target = pd.read_csv(f"../data/processed/{target_table_id}.csv")[target_column].copy()
        # TODO: Join on primary key and log row counts as sanity check
        return target, features
    else:
        # TODO: refactor to prevent SQL injection
        full_table_id = f"{project_id}.{dataset_id}.{table_id}"
        query = f"SELECT * FROM `{full_table_id}`"

    try:
        df = bq_client.query(query).to_dataframe()
        return df
    except Exception as e:
        logger.error(f"Error loading data from BigQuery: {str(e)}")
        raise e


def preprocess_training_data(
    target: pd.Series,
    features: pd.DataFrame,
    raw_data: pd.DataFrame | None = None,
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
    if raw_data:
        raw_data = raw_data.drop(columns=[["ID", "LOAD_TIMESTAMP"]].copy())
        features = raw_data.drop(columns=["target","g1_21","g2_21","c_28"]).copy()
        int_var = features.select_dtypes(include='int')
        convert_to_float = [col for col in int_var.columns if col not in cat_features]
        float_dict = {key: "float64" for key in convert_to_float}

        features = features.astype(float_dict)
        targets = raw_data["target"].copy()
    else:
        features = features.drop(columns=drop_columns).copy()
        target = target.drop(columns=drop_columns).copy()

    return cv_dataset = Pool(features, target, cat_features=categorical_features)


def write_data_to_bq(
    bq_client: bigquery.Client,
    raw_data = pd.DataFrame,
    project_id: str,
    dataset_id: str,
    table_id: str,
    ):
    """This will go into data_sim.py and is just a staging function for notebook code."""
    import pandas_gbq

    new_rows = raw.drop(columns=["ID","LOAD_TIMESTAMP"]).sample(5).reset_index(drop=True)
    new_rows["ID"] = new_rows.index + len(raw) + 1
    new_rows = new_rows.assign(LOAD_TIMESTAMP = datetime.now())

    pandas_gbq.to_gbq(
        new_rows, 
        'bq_code_challenge.test_bq_insert', 
        project_id=PROJECT_ID, 
        if_exists='append'
        ) # Options for if_exists: 'fail', 'replace', 'append'

    new_rows = new_rows.assign(LOAD_TIMESTAMP = str(datetime.now()))
    rows_to_insert = new_rows.to_dict(orient='records')

    errors = client.insert_rows_json('colt-allen-code-challenge.bq_code_challenge.test_bq_insert', rows_to_insert)
    if errors:
        print(f"Encountered errors while inserting rows: {errors}")
    else:
        print("New rows have been added.")


def monitor_data_drift(raw_data: pd.DataFrame):
    """Simple statistical checks for column variance.

    This assumes dbt is not being used and full pipeline is in a single container.
    """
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