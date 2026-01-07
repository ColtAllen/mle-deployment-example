"""Model information endpoints."""

from fastapi import APIRouter, HTTPException, Request

from src.common.exceptions import ModelNotFoundError
from src.common.schemas import ModelMetadata

router = APIRouter()


@router.get(
    "/model/info",
    response_model=ModelMetadata,
    summary="Model Information",
    description="Get information about the currently loaded model.",
)
async def get_model_info(request: Request) -> ModelMetadata:
    """
    Get information about the currently loaded model.

    Returns model metadata including:
    - Version
    - Creation timestamp
    - Performance metrics (accuracy, profit lift)
    - Training data statistics
    - Feature list
    """
    predictor = request.app.state.predictor

    if not predictor.is_loaded or predictor.metadata is None:
        raise ModelNotFoundError("No model loaded")

    return predictor.metadata


@router.get(
    "/model/versions",
    summary="Available Versions",
    description="List all available model versions in the registry.",
)
async def list_model_versions(request: Request) -> dict:
    """
    List all available model versions.

    Returns:
    - versions: List of all registered versions
    - latest: The latest (current) version
    - current: Currently loaded version
    """
    predictor = request.app.state.predictor

    try:
        versions = predictor.registry.list_versions()
        latest = predictor.registry.get_latest_version()
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Could not access model registry: {str(e)}",
        )

    return {
        "versions": versions,
        "latest": latest,
        "current": predictor.version,
        "total_count": len(versions),
    }


@router.get(
    "/model/feature-importance",
    summary="Feature Importance",
    description="Get feature importance scores from the loaded model.",
)
async def get_feature_importance(request: Request) -> dict:
    """
    Get feature importance scores.

    Returns importance scores for all 67 features,
    sorted by importance in descending order.
    """
    predictor = request.app.state.predictor

    if not predictor.is_loaded:
        raise ModelNotFoundError("No model loaded")

    importance = predictor.get_feature_importance()

    # Sort by importance
    sorted_features = sorted(
        importance.items(), key=lambda x: x[1], reverse=True
    )

    return {
        "feature_importance": dict(sorted_features),
        "model_version": predictor.version,
        "top_10_features": [f[0] for f in sorted_features[:10]],
    }


@router.post(
    "/model/reload",
    summary="Reload Model",
    description="Reload the model from the registry (admin endpoint).",
)
async def reload_model(
    request: Request,
    version: str | None = None,
) -> dict:
    """
    Reload the model from the registry.

    Optionally specify a version to load.
    If no version specified, loads the latest version.

    This is an admin endpoint - in production, you should
    protect this with additional authentication.
    """
    predictor = request.app.state.predictor

    old_version = predictor.version

    try:
        predictor.load_model(version)
        return {
            "status": "success",
            "previous_version": old_version,
            "new_version": predictor.version,
            "message": f"Model reloaded successfully to {predictor.version}",
        }
    except ModelNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=f"Model version not found: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to reload model: {str(e)}",
        )
