"""SmolVLM2 Edge Vision Agent package.

A real-time vision agent using SmolVLM2-2.2B for edge video analysis.
"""

__version__ = "0.1.0"
__author__ = "Edge Vision Team"

from .agent import VisionAgent
from .db import Database, Observation
from .vision import VisionEngine

__all__ = [
    "VisionAgent",
    "Database",
    "Observation",
    "VisionEngine",
]
