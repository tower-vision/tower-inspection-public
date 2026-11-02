from dataclasses import dataclass

from src.models import BaseModel


@dataclass
class Detection:
    """Una detección en coordenadas de la imagen original."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 en píxeles
    confidence: float
    class_id: int


class BaseDetector(BaseModel):
    """Modelo de detección: predice objetos como ``Detection``."""
