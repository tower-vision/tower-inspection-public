from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseModel(ABC):
    """Interfaz común a los modelos (detección y segmentación)."""

    @abstractmethod
    def train(self, config: dict[str, Any], device: str) -> Path:
        """
        Entrena el modelo con la configuración y el dispositivo indicados.

        Args:
            config (dict[str, Any]): Parámetros de entrenamiento, incluida la ruta data
                al dataset YOLO.
            device (str): Dispositivo de entrenamiento, por ejemplo, cpu, mps o 0 para
                CUDA.

        Returns:
            Path: Ruta al mejor checkpoint del entrenamiento.
        """
        ...

    @abstractmethod
    def predict(
        self,
        image: Path | str,
        confidence: float,
        **kwargs: Any,
    ) -> list[Any]:
        """
        Predice los objetos presentes en una imagen.

        Args:
            image (Path | str): Ruta a la imagen que se procesará.
            confidence (float): Umbral mínimo de confianza de las predicciones.
            **kwargs (Any): Opciones adicionales de inferencia, como imgsz o save.

        Returns:
            list[Any]: Predicciones del modelo en las coordenadas de la imagen original.
        """
        ...

    @abstractmethod
    def evaluate(
        self,
        data: Path | str,
        split: str,
        **kwargs: Any,
    ) -> dict[str, float]:
        """
        Evalúa el modelo sobre una partición del dataset YOLO.

        Args:
            data (Path | str): Ruta al archivo data.yaml del dataset.
            split (str): Partición que se evaluará, por ejemplo, val o test.
            **kwargs (Any): Opciones adicionales de evaluación, como imgsz o device.

        Returns:
            dict[str, float]: Precisión, recall, mAP50 y mAP50-95 del modelo, con las
                claves precision, recall, map50 y map50_95.
        """
        ...

    @abstractmethod
    def save_weights(self, destination: Path | str, name: str) -> None:
        """
        Guarda los pesos del modelo en la ubicación indicada.

        Args:
            destination (Path | str): Carpeta de destino de los pesos.
            name (str): Nombre del archivo de pesos, incluida su extensión.

        Returns:
            None: No devuelve ningún valor.
        """
        ...
