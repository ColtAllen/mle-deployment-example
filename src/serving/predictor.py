"""Model loading and prediction functions."""

import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from catboost import CatBoost
from loguru import logger

from src.common import GCSClient
from src.common.config import load_config
from src.serving.exceptions import PredictionError
from src.serving.schemas import get_pre_campaign_features

__all__ = ["load_model_from_gcs", "predict"]


def load_model_from_gcs(uri: str) -> CatBoost:
    """Download and load CatBoost model from GCS.

    Args:
        uri: GCS URI in gs://bucket/path format

    Returns:
        Loaded CatBoostClassifier model
    """
    logger.info(f"Loading model from: {uri}")

    gcs_client, blob_path = GCSClient.from_uri(uri)

    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = Path(tmpdir) / "model.cbm"
        gcs_client.download_file(blob_path=blob_path, local_path=str(local_path))

        model = CatBoost()
        model.load_model(str(local_path))

    logger.info("Model loaded successfully")
    return model


def predict(
    model: CatBoost,
    features_list: list[dict[str, float]],
    prediction_type: str = "Class",
) -> list[dict[str, Any]]:
    """Make predictions for a batch of feature dictionaries.

    Args:
        model: Loaded CatBoostClassifier
        features_list: List of feature dictionaries
        prediction_type: CatBoost prediction type (default: "Class")

    Returns:
        List of prediction results with prediction and probabilities

    Raises:
        PredictionError: If prediction fails or features are invalid
    """
    try:
        expected = set(get_pre_campaign_features())
        for i, features in enumerate(features_list):
            missing = expected - set(features.keys())
            if missing:
                raise PredictionError(f"Sample {i}: missing features {sorted(missing)}")

        df = pd.DataFrame(features_list)
        df = df[list(get_pre_campaign_features())]

        # Convert categorical features to int (CatBoost requires int or str, not float)
        cat_features = load_config().training.categorical_features
        for col in cat_features:
            if col in df.columns:
                df[col] = df[col].astype(int)

        predictions = (
            model.predict(df, prediction_type=prediction_type).flatten().astype(int).tolist()
        )

        return [
            {
                "prediction": pred,
            }
            for pred in predictions
        ]

    except PredictionError:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise PredictionError(str(e)) from e
