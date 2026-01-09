"""Health check endpoints."""

from litestar import Controller, get

from src.serving.predictor import VertexAIPredictor
from src.serving.schemas import HealthResponse


class HealthController(Controller):
    """Health check endpoints."""

    path = ""

    @get("/")
    async def root(self) -> dict:
        """Root endpoint with API info."""
        return {
            "name": "Customer Profitability Prediction API",
            "version": "2.0.0",
            "docs": "/schema",
            "health": "/health",
        }

    @get("/health")
    async def health(self, predictor: VertexAIPredictor) -> HealthResponse:
        """Health check endpoint."""
        return HealthResponse(
            status="healthy" if predictor.is_loaded else "degraded",
            model_loaded=predictor.is_loaded,
            model_name=predictor.model_name,
        )
