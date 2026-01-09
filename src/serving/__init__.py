"""Litestar serving module for model inference."""

from src.serving.app import create_app
from src.serving.predictor import VertexAIPredictor

__all__ = [
    "VertexAIPredictor",
    "create_app",
]
