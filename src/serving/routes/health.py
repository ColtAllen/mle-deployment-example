"""Health check endpoints."""

from fastapi import APIRouter, Request

from src.common.schemas import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check API and model health status.",
)
async def health_check(request: Request) -> HealthResponse:
    """
    Health check endpoint.

    Returns current health status including:
    - API status
    - Model loaded state
    - Model version (if loaded)
    """
    predictor = request.app.state.predictor

    return HealthResponse(
        status="healthy",
        model_loaded=predictor.is_loaded,
        model_version=predictor.version,
    )


@router.get(
    "/",
    summary="Root",
    description="API root endpoint with basic info.",
)
async def root() -> dict:
    """Root endpoint with API info."""
    return {
        "name": "Customer Profitability Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
