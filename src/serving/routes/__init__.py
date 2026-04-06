"""API route controllers."""

from src.serving.routes.health import HealthController
from src.serving.routes.predict import PredictController

__all__ = ["HealthController", "PredictController"]
