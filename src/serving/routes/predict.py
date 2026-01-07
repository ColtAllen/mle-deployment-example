"""Prediction endpoints."""

import random

from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.common.exceptions import ModelNotFoundError, PredictionError
from src.common.schemas import PredictionRequest, PredictionResponse
from src.config import Settings
from src.data_sim.generator import DataGenerator, GeneratorConfig

router = APIRouter()

# API Key security (optional, based on settings)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    request: Request, api_key: str | None = Security(api_key_header)
) -> str | None:
    """Verify API key if authentication is enabled."""
    settings: Settings = request.app.state.settings

    # If no API key is configured, allow all requests
    if not settings.api_key:
        return None

    if api_key != settings.api_key:
        raise HTTPException(
            status_code=403,
            detail="Invalid or missing API key",
        )

    return api_key


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Make Prediction",
    description="Predict which customer group will be most profitable.",
)
async def predict(
    request: Request,
    prediction_request: PredictionRequest,
    api_key: str | None = Depends(verify_api_key),
) -> PredictionResponse:
    """
    Make a prediction for customer group profitability.

    Requires 67 pre-campaign features:
    - g1_1 to g1_20: Group 1 features
    - g2_1 to g2_20: Group 2 features
    - c_1 to c_27: Comparison features

    Returns:
    - prediction: Class label (0=neither, 1=group1, 2=group2)
    - probabilities: Probability for each class
    - interpretation: Human-readable explanation
    - expected_profit: Expected profit from optimal decision
    - model_version: Version of model used
    """
    predictor = request.app.state.predictor

    if not predictor.is_loaded:
        raise ModelNotFoundError("No model loaded")

    try:
        return predictor.predict(prediction_request)
    except PredictionError:
        raise
    except Exception as e:
        raise PredictionError(str(e)) from e


@router.get(
    "/predict/demo",
    response_model=PredictionResponse,
    summary="Demo Prediction",
    description="Make a prediction with randomly generated features.",
)
async def predict_demo(request: Request) -> PredictionResponse:
    """
    Demo prediction endpoint.

    Generates random feature values and returns a prediction.
    Useful for testing and demonstration purposes.

    No authentication required.
    """
    predictor = request.app.state.predictor

    if not predictor.is_loaded:
        raise ModelNotFoundError("No model loaded")

    # Generate random sample
    generator = DataGenerator(
        GeneratorConfig(n_samples=1, random_seed=random.randint(0, 100000))
    )
    sample = generator.generate()

    # Create prediction request
    features = {col: float(sample[col].iloc[0]) for col in PRE_CAMPAIGN_FEATURES}
    prediction_request = PredictionRequest(**features)

    return predictor.predict(prediction_request)


@router.post(
    "/predict/batch",
    response_model=list[PredictionResponse],
    summary="Batch Predictions",
    description="Make predictions for multiple samples.",
)
async def predict_batch(
    request: Request,
    prediction_requests: list[PredictionRequest],
    api_key: str | None = Depends(verify_api_key),
) -> list[PredictionResponse]:
    """
    Make predictions for multiple samples.

    Accepts a list of prediction requests and returns a list of responses.
    Maximum batch size: 100 samples.
    """
    if len(prediction_requests) > 100:
        raise HTTPException(
            status_code=400,
            detail="Maximum batch size is 100 samples",
        )

    predictor = request.app.state.predictor

    if not predictor.is_loaded:
        raise ModelNotFoundError("No model loaded")

    return predictor.predict_batch(prediction_requests)
