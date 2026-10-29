"""Interfaces e implementaciones de modelos de detección."""

from .base import BaseDetector, Detection
from .yolo import YOLODetector

__all__ = ["BaseDetector", "Detection", "YOLODetector"]
