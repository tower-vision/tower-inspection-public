"""Interfaces y tipos públicos para los modelos del proyecto.

Los adaptadores concretos (por ejemplo, YOLO) se importan desde sus módulos
para evitar cargar dependencias de inferencia al importar las interfaces.
"""

from .base import BaseModel
from .detection.base import BaseDetector, Detection
from .segmentation.base import BaseSegmenter, StructureMask

__all__ = [
    "BaseDetector",
    "BaseModel",
    "BaseSegmenter",
    "Detection",
    "StructureMask",
]
