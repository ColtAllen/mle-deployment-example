"""FastAPI serving module for model inference."""

from src.serving.app import create_app
from src.serving.predictor import ModelPredictor

__all__ = [
    "create_app",
    "ModelPredictor",
]
