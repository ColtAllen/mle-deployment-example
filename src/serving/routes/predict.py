"""Prediction endpoints."""

from catboost import CatBoost
from litestar import Controller, get, post
from litestar.exceptions import ClientException

from src.common.config import load_config
from src.serving.predictor import predict
from src.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionResponse,
    get_demo_features,
)


class PredictController(Controller):
    """Prediction endpoints."""

    path = "/predict"

    @post("/batch")
    async def predict_batch(
        self,
        model: CatBoost,
        data: BatchPredictionRequest,
    ) -> BatchPredictionResponse:
        """Make batch predictions for multiple samples.

        Args:
            model: Injected CatBoostClassifier model.
            data: Request containing list of feature dictionaries.

        Returns:
            BatchPredictionResponse with predictions for each sample.

        Raises:
            ClientException: If batch size exceeds configured maximum.
        """
        settings = load_config()
        max_batch_size = settings.serving.max_batch_size

        if len(data.predictions) > max_batch_size:
            raise ClientException(
                detail=f"Maximum batch size is {max_batch_size} samples", status_code=400
            )

        results = predict(model, data.predictions, prediction_type=settings.serving.prediction_type)

        return BatchPredictionResponse(
            predictions=[
                PredictionResponse.from_prediction(prediction=r["prediction"]) for r in results
            ]
        )

    @get("/demo")
    async def predict_demo(self, model: CatBoost) -> PredictionResponse:
        """Demo prediction using static sample data.

        Args:
            model: Injected CatBoostClassifier model.

        Returns:
            PredictionResponse for the demo sample.
        """
        settings = load_config()
        demo_features = get_demo_features()

        results = predict(model, [demo_features], prediction_type=settings.serving.prediction_type)
        result = results[0]

        return PredictionResponse.from_prediction(prediction=result["prediction"])

    @get("/example-request")
    async def example_request(self) -> dict[str, list[dict[str, float]]]:
        """Return example request body for /predict/batch endpoint.

        Returns:
            Example BatchPredictionRequest format with demo features.
        """
        return {"predictions": [get_demo_features()]}
