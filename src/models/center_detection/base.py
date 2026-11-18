from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..base import BaseModel


@dataclass
class CenterDetection:
    """Centro (x, y) en píxeles de la imagen de entrada."""

    center: tuple[int, int]
    confidence: float
    class_id: int


Center = CenterDetection


class BaseCenterDetector(BaseModel):
    """Interfaz para detectores que devuelven puntos."""

    @abstractmethod
    def predict(
        self, image: Path | str, confidence: float, **kwargs: Any
    ) -> list[CenterDetection]: ...
