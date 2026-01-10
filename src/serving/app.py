"""Litestar application factory."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from litestar import Litestar, Request, Response
from litestar.config.cors import CORSConfig
from litestar.di import Provide
from litestar.status_codes import HTTP_500_INTERNAL_SERVER_ERROR, HTTP_503_SERVICE_UNAVAILABLE
from loguru import logger

from src.common.config import Settings, load_config
from src.serving.exceptions import ModelNotFoundError, PredictionError
from src.serving.predictor import VertexAIPredictor
from src.serving.routes.health import HealthController
from src.serving.routes.model_info import ModelInfoController
from src.serving.routes.predict import PredictController

_predictor: VertexAIPredictor | None = None


async def get_predictor() -> VertexAIPredictor:
    """Dependency provider for predictor."""
    if _predictor is None:
        raise RuntimeError("Predictor not initialized")
    return _predictor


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
    """Create Litestar application."""
    settings = settings or load_config()

    @asynccontextmanager
    async def lifespan(app: Litestar) -> AsyncGenerator[None]:
        """Load model on startup."""
        global _predictor
        logger.info("Starting application...")

        _predictor = VertexAIPredictor(settings=settings)

        try:
            _predictor.load_model()
            logger.info(f"Model loaded: {_predictor.model_name}")
        except Exception as e:
            logger.warning(f"Could not load model on startup: {e}")
            logger.warning("Application starting without model")

        yield

        logger.info("Shutting down application...")

    return Litestar(
        route_handlers=[
            HealthController,
            PredictController,
            ModelInfoController,
        ],
        lifespan=[lifespan],
        dependencies={"predictor": Provide(get_predictor)},
        cors_config=CORSConfig(allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
        exception_handlers={
            ModelNotFoundError: model_not_found_handler,
            PredictionError: prediction_error_handler,
        },
    )


app = create_app()
