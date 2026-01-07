"""FastAPI application factory."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.common.exceptions import (
    DataValidationError,
    ModelNotFoundError,
    PipelineError,
    PredictionError,
)
from src.config import Settings
from src.serving.predictor import ModelPredictor
from src.serving.routes import examples, health, model_info, predict


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Create and configure FastAPI application.

    Args:
        settings: Application settings (uses defaults if not provided)

    Returns:
        Configured FastAPI application
    """
    settings = settings or Settings()

    # Create predictor instance
    predictor = ModelPredictor(settings=settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """Application lifespan handler."""
        logger.info("Starting application...")

        # Load model on startup
        try:
            predictor.load_model()
            logger.info(f"Model loaded: {predictor.version}")
        except ModelNotFoundError as e:
            logger.warning(f"Could not load model on startup: {e}")
            logger.warning("Application starting without model - /predict will fail")

        yield

        logger.info("Shutting down application...")

    # Create app
    app = FastAPI(
        title="Customer Profitability Prediction API",
        description=(
            "API for predicting which customer group will be most profitable "
            "after a marketing campaign. Returns predictions with class probabilities "
            "and expected profit calculations."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Store predictor in app state
    app.state.predictor = predictor
    app.state.settings = settings

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register exception handlers
    _register_exception_handlers(app)

    # Include routers
    app.include_router(health.router, tags=["Health"])
    app.include_router(predict.router, tags=["Predictions"])
    app.include_router(examples.router, tags=["Examples"])
    app.include_router(model_info.router, tags=["Model"])

    return app


def _register_exception_handlers(app: FastAPI) -> None:
    """Register custom exception handlers."""

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(
        request: Request, exc: ModelNotFoundError
    ) -> JSONResponse:
        logger.error(f"Model not found: {exc}")
        return JSONResponse(
            status_code=503,
            content={
                "error": "Model Not Found",
                "message": str(exc),
                "detail": {"version": exc.version},
            },
        )

    @app.exception_handler(PredictionError)
    async def prediction_error_handler(
        request: Request, exc: PredictionError
    ) -> JSONResponse:
        logger.error(f"Prediction error: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Prediction Error",
                "message": str(exc),
            },
        )

    @app.exception_handler(DataValidationError)
    async def validation_error_handler(
        request: Request, exc: DataValidationError
    ) -> JSONResponse:
        logger.error(f"Validation error: {exc}")
        return JSONResponse(
            status_code=422,
            content={
                "error": "Validation Error",
                "message": str(exc),
                "detail": {"invalid_fields": exc.invalid_fields},
            },
        )

    @app.exception_handler(PipelineError)
    async def pipeline_error_handler(
        request: Request, exc: PipelineError
    ) -> JSONResponse:
        logger.error(f"Pipeline error: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Pipeline Error",
                "message": str(exc),
                "detail": exc.details,
            },
        )


# Create default app instance
app = create_app()
