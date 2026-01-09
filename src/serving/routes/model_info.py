"""Model information endpoint."""

from litestar import Controller, get

from src.serving.exceptions import ModelNotFoundError
from src.serving.predictor import VertexAIPredictor
from src.serving.schemas import ModelInfoResponse


class ModelInfoController(Controller):
    """Model information endpoint."""

    path = "/model"

    @get("/info")
    async def get_model_info(self, predictor: VertexAIPredictor) -> ModelInfoResponse:
        """Get information about the currently loaded model."""
        if not predictor.is_loaded:
            raise ModelNotFoundError("No model loaded")

        metadata = predictor.metadata

        return ModelInfoResponse(
            display_name=metadata.get("display_name", "unknown"),
            resource_name=metadata.get("resource_name", ""),
            version_id=metadata.get("version_id"),
            create_time=metadata.get("create_time"),
            labels=metadata.get("labels", {}),
        )
