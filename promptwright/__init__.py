"""
promptwright - LLM-powered synthetic dataset generator.
Generates fine-tuning and benchmark datasets from a topic and config.
"""

__version__ = "1.0.0"
__author__ = "Lethe044"

from .generator import DatasetGenerator
from .models import DatasetConfig, DatasetFormat, DifficultyLevel, GeneratedSample

__all__ = [
    "DatasetGenerator",
    "DatasetConfig",
    "DatasetFormat",
    "DifficultyLevel",
    "GeneratedSample",
]
