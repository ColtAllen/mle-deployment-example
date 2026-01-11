"""Litestar application factory."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from catboost import CatBoostClassifier
from litestar import Litestar, Request, Response
from litestar.config.cors import CORSConfig
from litestar.di import Provide
from litestar.status_codes import HTTP_500_INTERNAL_SERVER_ERROR, HTTP_503_SERVICE_UNAVAILABLE
from loguru import logger

from src.common.config import Settings, load_config
from src.serving.exceptions import ModelNotFoundError, PredictionError
from src.serving.predictor import load_model_from_gcs
from src.serving.routes.health import HealthController
from src.serving.routes.predict import PredictController

__all__ = ["app", "create_app"]

_model: CatBoostClassifier | None = None


async def get_model() -> CatBoostClassifier:
    """Dependency provider for model (raises if not loaded)."""
    if _model is None:
        raise ModelNotFoundError("Model not loaded")
    return _model


async def get_model_optional() -> CatBoostClassifier | None:
    """Dependency provider for model (returns None if not loaded)."""
    return _model


def model_not_found_handler(request: Request, exc: ModelNotFoundError) -> Response:
    """Handle ModelNotFoundError."""
    logger.error(f"Model not found: {exc}")
    return Response(
        content={"error": "Model Not Found", "message": str(exc)},
        status_code=HTTP_503_SERVICE_UNAVAILABLE,
    )


def prediction_error_handler(request: Request, exc: PredictionError) -> Response:
    """Handle PredictionError."""
    logger.error(f"Prediction error: {exc}")
    return Response(
        content={"error": "Prediction Error", "message": str(exc)},
        status_code=HTTP_500_INTERNAL_SERVER_ERROR,
    )


def create_app(settings: Settings | None = None) -> Litestar:
    """Create Litestar application.

    Args:
        settings: Optional settings override for testing. If None, loads from config.yaml.

    Returns:
        Configured Litestar application instance.
    """
    settings = settings or load_config()

    @asynccontextmanager
    async def lifespan(app: Litestar) -> AsyncGenerator[None]:
        """Load model on startup."""
        global _model
        logger.info("Starting application...")

        model_uri = (
            f"gs://{settings.vertex_ai.staging_bucket}"
            f"/{settings.vertex_ai.model_gcs_path}/latest/model.cbm"
        )

        try:
            _model = load_model_from_gcs(model_uri)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load model on startup: {e}")
            logger.warning("Application starting without model")

        yield

        logger.info("Shutting down application...")

    return Litestar(
        route_handlers=[
            HealthController,
            PredictController,
        ],
        lifespan=[lifespan],
        dependencies={
            "model": Provide(get_model),
            "model_optional": Provide(get_model_optional),
        },
        cors_config=CORSConfig(allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
        exception_handlers={
            ModelNotFoundError: model_not_found_handler,
            PredictionError: prediction_error_handler,
        },
    )


app = create_app()
