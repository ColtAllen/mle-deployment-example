"""Data simulation module for generating synthetic customer group data."""

from src.data_sim.corruption import CorruptionConfig, DataCorruptor
from src.data_sim.generator import DataGenerator, GeneratorConfig

__all__ = [
    "DataGenerator",
    "GeneratorConfig",
    "DataCorruptor",
    "CorruptionConfig",
]
