"""Prediction endpoints."""

import json
from pathlib import Path

from litestar import Controller, get, post
from litestar.exceptions import ClientException

from src.serving.exceptions import ModelNotFoundError
from src.serving.predictor import VertexAIPredictor
from src.serving.schemas import BatchPredictionRequest, BatchPredictionResponse, PredictionResponse

DEMO_DATA_PATH = Path(__file__).parent.parent.parent.parent / "data" / "demo_features.json"


class PredictController(Controller):
    """Prediction endpoints."""

    path = "/predict"

    @post("/batch")
    async def predict_batch(
        self,
        predictor: VertexAIPredictor,
        data: BatchPredictionRequest,
    ) -> BatchPredictionResponse:
        """Make predictions for one or more samples."""
        if not predictor.is_loaded:
            raise ModelNotFoundError("No model loaded")

        if len(data.predictions) > 100:
            raise ClientException(detail="Maximum batch size is 100 samples", status_code=400)

        results = predictor.predict(data.predictions)

        return BatchPredictionResponse(
            predictions=[
                PredictionResponse(
                    prediction=r["prediction"],
                    probabilities=r["probabilities"],
                )
                for r in results
            ]
        )

    @get("/demo")
    async def predict_demo(self, predictor: VertexAIPredictor) -> PredictionResponse:
        """Demo prediction using static sample data."""
        if not predictor.is_loaded:
            raise ModelNotFoundError("No model loaded")

        with DEMO_DATA_PATH.open() as f:
            demo_features = json.load(f)

        results = predictor.predict([demo_features])
        result = results[0]

        return PredictionResponse(
            prediction=result["prediction"],
            probabilities=result["probabilities"],
        )
