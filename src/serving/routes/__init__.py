"""API route definitions."""

from src.serving.routes import examples, health, model_info, predict

__all__ = ["examples", "health", "model_info", "predict"]
