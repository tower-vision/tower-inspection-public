from dataclasses import dataclass

from src.models import BaseModel


@dataclass
class StructureMask:
    """Una máscara de estructura en coordenadas de la imagen original."""

    polygon: list[tuple[float, float]]  # vértices (x, y) en píxeles
    confidence: float
    class_id: int


class BaseSegmenter(BaseModel):
    """Modelo de segmentación: predice máscaras como ``StructureMask``."""
