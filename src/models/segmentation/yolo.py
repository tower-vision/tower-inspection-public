from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from .base import BaseSegmenter, StructureMask


class YOLOSegmenter(BaseSegmenter):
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
        config = config.copy()
        if isinstance(config.get("augmentations"), dict):
            from src.utils.augmentations import build_albumentations

            config["augmentations"] = build_albumentations(config["augmentations"])
        self.model.train(**config, device=device)
        return Path(self.model.trainer.best)

    def predict(
        self,
        image: Path | str | np.ndarray,
        confidence: float,
        **kwargs: Any,
    ) -> list[StructureMask]:
        """
        Predice los objetos presentes en una imagen.

        Args:
            image (Path | str): Ruta a la imagen que se procesará.
            confidence (float): Umbral mínimo de confianza de las predicciones.
            **kwargs (Any): Opciones adicionales de inferencia, como imgsz o save.

        Returns:
            list[StructureMask]: Polígonos (x, y) en píxeles, confianza y clase; lista
                vacía si no hay máscaras.
        """
        result = self.model.predict(
            source=str(image) if isinstance(image, (Path, str)) else image,
            conf=confidence,
            **kwargs,
        )[0]

        masks = result.masks
        if masks is None:
            return []

        boxes = result.boxes
        return [
            StructureMask(
                polygon=[(float(x), float(y)) for x, y in polygon],
                confidence=float(score),
                class_id=int(class_id),
            )
            for polygon, score, class_id in zip(
                masks.xy,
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
            dict[str, float]: Precisión, recall, mAP50 y mAP50-95 de las máscaras, con
                las claves precision, recall, map50 y map50_95.
        """
        metrics = self.model.val(
            data=str(data),
            split=split,
            **kwargs,
        )

        return {
            "precision": float(metrics.seg.mp),
            "recall": float(metrics.seg.mr),
            "map50": float(metrics.seg.map50),
            "map50_95": float(metrics.seg.map),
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
