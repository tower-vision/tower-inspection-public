from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .base import BaseDetector, Detection


class YOLODetector(BaseDetector):
    def __init__(self, model: Path | str):
        """
        Inicializa el modelo YOLO a partir de pesos o una configuración.

        Args:
            model (Path | str): Ruta o nombre del checkpoint o de la configuración que
                recibe Ultralytics YOLO.

        Returns:
            None: No devuelve ningún valor.
        """
        self.model = YOLO(model)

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
        self.model.train(**config, device=device)
        return Path(self.model.trainer.best)

    def predict(
        self,
        image: Path | str,
        confidence: float,
        **kwargs: Any,
    ) -> list[Detection]:
        """
        Predice los objetos presentes en una imagen.

        Args:
            image (Path | str): Ruta a la imagen que se procesará.
            confidence (float): Umbral mínimo de confianza de las predicciones.
            **kwargs (Any): Opciones adicionales de inferencia, como imgsz o save.

        Returns:
            list[Detection]: Cajas (x1, y1, x2, y2) en píxeles, confianza y clase; lista
                vacía si no hay detecciones.
        """
        result = self.model.predict(
            source=str(image),
            conf=confidence,
            **kwargs,
        )[0]

        boxes = result.boxes
        if boxes is None:
            return []

        return [
            Detection(
                bbox=tuple(coords),
                confidence=float(score),
                class_id=int(class_id),
            )
            for coords, score, class_id in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
            )
        ]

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
            dict[str, float]: Precisión, recall, mAP50 y mAP50-95 de las cajas, con las
                claves precision, recall, map50 y map50_95.
        """
        metrics = self.model.val(
            data=str(data),
            split=split,
            **kwargs,
        )

        return {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        }

    def save_weights(self, destination: Path | str, name: str) -> None:
        """
        Guarda los pesos del modelo en la ubicación indicada.

        Args:
            destination (Path | str): Carpeta de destino de los pesos.
            name (str): Nombre del archivo de pesos, incluida su extensión.

        Returns:
            None: No devuelve ningún valor.
        """
        self.model.save(Path(destination) / name)
