from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseModel(ABC):
    """Interfaz común a los modelos (detección y segmentación)."""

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
    ) -> list[Any]:
        """Devuelve las predicciones de una imagen."""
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
