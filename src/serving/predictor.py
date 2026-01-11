"""Model loading and prediction functions."""

import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from catboost import CatBoostClassifier
from loguru import logger

from src.common import GCSClient
from src.serving.exceptions import PredictionError
from src.serving.schemas import get_pre_campaign_features

__all__ = ["load_model_from_gcs", "predict"]


def load_model_from_gcs(uri: str) -> CatBoostClassifier:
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

        model = CatBoostClassifier()
        model.load_model(str(local_path))

    logger.info("Model loaded successfully")
    return model


def predict(
    model: CatBoostClassifier,
    features_list: list[dict[str, float]],
) -> list[dict[str, Any]]:
    """Make predictions for a batch of feature dictionaries.

    Args:
        model: Loaded CatBoostClassifier
        features_list: List of feature dictionaries

    Returns:
        List of prediction results with prediction and probabilities

    Raises:
        PredictionError: If prediction fails
    """
    try:
        df = pd.DataFrame(features_list)
        df = df[get_pre_campaign_features()]

        predictions = model.predict(df).flatten().astype(int).tolist()
        probabilities = model.predict_proba(df).tolist()

        return [
            {
                "prediction": pred,
                "probabilities": {str(i): float(p) for i, p in enumerate(proba)},
            }
            for pred, proba in zip(predictions, probabilities, strict=True)
        ]

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise PredictionError(str(e)) from e
