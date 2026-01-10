"""Simplified model prediction service using Vertex AI."""

import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from catboost import CatBoostClassifier
from google.cloud import aiplatform, storage
from loguru import logger

from src.common.config import Settings
from src.serving.exceptions import ModelNotFoundError, PredictionError
from src.serving.schemas import get_pre_campaign_features


class VertexAIPredictor:
    """Predictor that loads models from Vertex AI Model Registry."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: CatBoostClassifier | None = None
        self._metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str | None:
        return self._metadata.get("display_name")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def load_model(self) -> None:
        """Load model from Vertex AI Model Registry."""
        try:
            aiplatform.init(
                project=self.settings.gcp.project_id,
                location=self.settings.gcp.region,
            )

            model_resource = (
                f"projects/{self.settings.gcp.project_id}"
                f"/locations/{self.settings.gcp.region}"
                f"/models/{self.settings.vertex_ai.model_id}"
            )
            model = aiplatform.Model(model_resource)
            logger.info(f"Loading model: {model.display_name}")

            with tempfile.TemporaryDirectory() as tmpdir:
                local_path = Path(tmpdir) / "model.cbm"
                self._download_artifact(model.gca_resource.artifact_uri, local_path)

                self._model = CatBoostClassifier()
                self._model.load_model(str(local_path))

            self._metadata = {
                "display_name": model.display_name,
                "resource_name": model.resource_name,
                "version_id": model.version_id,
                "create_time": model.create_time.isoformat() if model.create_time else None,
                "labels": dict(model.labels) if model.labels else {},
            }

            logger.info(f"Model loaded: {model.display_name}")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise ModelNotFoundError(self.settings.vertex_ai.model_id) from e

    def _download_artifact(self, gcs_uri: str, local_path: Path) -> None:
        """Download model artifact from GCS."""
        parts = gcs_uri.replace("gs://", "").split("/", 1)
        bucket_name = parts[0]
        blob_path = parts[1] if len(parts) > 1 else ""

        if not blob_path.endswith(".cbm"):
            blob_path = f"{blob_path}/model.cbm"

        client = storage.Client(project=self.settings.gcp.project_id)
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.download_to_filename(str(local_path))

    def predict(self, features_list: list[dict[str, float]]) -> list[dict[str, Any]]:
        """Make predictions for a batch of feature dictionaries."""
        if not self.is_loaded:
            raise PredictionError("Model not loaded")

        try:
            df = pd.DataFrame(features_list)
            df = df[get_pre_campaign_features()]

            if self._model is None:
                raise PredictionError("Model not initialized - call load_model() first")
            predictions = self._model.predict(df).flatten().astype(int).tolist()
            probabilities = self._model.predict_proba(df).tolist()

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
