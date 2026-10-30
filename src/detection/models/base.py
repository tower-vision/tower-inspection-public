from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Detection:
    """Una detección en coordenadas de la imagen original."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 en píxeles
    confidence: float
    class_id: int


class BaseDetector(ABC):
    @abstractmethod
    def train(self, config: dict[str, Any], device: str) -> Path:
        """Entrena y devuelve la ruta al mejor checkpoint."""
        ...

    @abstractmethod
    def predict(
        self,
        image: Path | str,
        confidence: float,
        **kwargs: Any,
    ) -> list[Detection]:
        """Devuelve las detecciones de una imagen."""
        ...

    @abstractmethod
    def evaluate(
        self,
        data: Path | str,
        split: str,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Devuelve las métricas de evaluación."""
        ...

    @abstractmethod
    def save_weights(self, destination: Path | str, name: str) -> None:
        """Guarda los pesos del modelo."""
        ...
