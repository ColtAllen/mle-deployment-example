"""Health check endpoints."""

from catboost import CatBoostClassifier
from litestar import Controller, get

from src.serving.schemas import HealthResponse


class HealthController(Controller):
    """Health check endpoints."""

    path = ""

    @get("/")
    async def root(self) -> dict[str, str]:
        """Root endpoint with API info.

        Returns:
            Dict with API name, version, and endpoint paths.
        """
        return {
            "name": "Customer Profitability Prediction API",
            "version": "2.0.0",
            "docs": "/schema",
            "health": "/health",
        }

    @get("/health")
    async def health(self, model_optional: CatBoostClassifier | None) -> HealthResponse:
        """Health check endpoint.

        Args:
            model_optional: Injected model, None if not loaded.

        Returns:
            HealthResponse with status and model availability.
        """
        model_loaded = model_optional is not None
        return HealthResponse(
            status="healthy" if model_loaded else "degraded",
            model_loaded=model_loaded,
        )
