from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rfdetr
import torch

from src.utils.images import read_image

from .base import BaseDetector, Detection


class RFDETRDetector(BaseDetector):
    def __init__(self, model: Path | str = "rfdetr-medium", **kwargs: Any):
        """
        Inicializa el modelo RF-DETR a partir de una variante o un checkpoint.

        Args:
            model (Path | str): Alias de la variante RF-DETR o ruta al checkpoint local.
            **kwargs (Any): Opciones del constructor, como device o resolution.

        Returns:
            None: No devuelve ningún valor.
        """

        variants = {
            "rfdetr-nano": rfdetr.RFDETRNano,
            "rfdetr-small": rfdetr.RFDETRSmall,
            "rfdetr-medium": rfdetr.RFDETRMedium,
            "rfdetr-large": rfdetr.RFDETRLarge,
        }
        self.model = (
            variants[model](**kwargs)
            if model in variants
            else rfdetr.RFDETR.from_checkpoint(str(model), **kwargs)
        )

    def train(self, config: dict[str, Any], device: str) -> Path:
        """
        Entrena el modelo con la configuración y el dispositivo indicados.

        Args:
            config (dict[str, Any]): Parámetros nativos de RF-DETR. También acepta data
                como ruta al archivo data.yaml del dataset YOLO.
            device (str): Dispositivo de entrenamiento, por ejemplo, cpu, mps o 0 para
                CUDA.

        Returns:
            Path: Ruta al mejor checkpoint del entrenamiento.
        """
        config = config.copy()
        if "data" in config:
            config["dataset_dir"] = str(Path(config.pop("data")).parent)
        device = f"cuda:{device}" if str(device).isdigit() else device
        self.model.train(**config, device=device)
        return Path(config.get("output_dir", "output")) / "checkpoint_best_total.pth"

    def predict(
        self,
        image: Path | str | np.ndarray,
        confidence: float,
        **kwargs: Any,
    ) -> list[Detection]:
        """
        Predice los objetos presentes en una imagen.

        Args:
            image (Path | str): Ruta a la imagen que se procesará.
            confidence (float): Umbral mínimo de confianza de las predicciones.
            **kwargs (Any): Opciones adicionales de inferencia, como shape o antialias.

        Returns:
            list[Detection]: Cajas (x1, y1, x2, y2) en píxeles, confianza y clase; lista
                vacía si no hay detecciones.
        """
        return self.predict_batch([image], confidence=confidence, **kwargs)[0]

    def predict_batch(
        self,
        images,
        confidence: float,
        **kwargs,
    ) -> list[list[Detection]]:
        """
        Procesa arrays BGR en memoria con una sola llamada por lote.
        """
        if not images:
            return []
        images = [
            cv2.cvtColor(
                image if isinstance(image, np.ndarray) else read_image(Path(image)),
                cv2.COLOR_BGR2RGB,
            )
            for image in images
        ]
        if "imgsz" in kwargs:
            size = kwargs.pop("imgsz")
            kwargs["shape"] = (size, size)
        results = self.model.predict(images, threshold=confidence, **kwargs)
        return [
            [
                Detection(tuple(float(x) for x in box), float(score), int(class_id))
                for box, score, class_id in zip(
                    result.xyxy,
                    result.confidence,
                    result.class_id,
                )
            ]
            for result in results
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
            **kwargs (Any): Opciones adicionales de evaluación, como resolution o device.

        Returns:
            dict[str, float]: Precisión, recall, mAP50 y mAP50-95 de las cajas, con las
                claves precision, recall, map50 y map50_95.
        """
        if "imgsz" in kwargs:
            kwargs["resolution"] = kwargs.pop("imgsz")
        if "device" in kwargs:
            device = str(kwargs["device"])
            kwargs["device"] = f"cuda:{device}" if device.isdigit() else device
        data = Path(data)
        metrics = self.model.evaluate(
            dataset_dir=str(data.parent if data.suffix in {".yaml", ".yml"} else data),
            split=split,
            **kwargs,
        )
        return {
            "precision": float(metrics[f"{split}/precision"]),
            "recall": float(metrics[f"{split}/recall"]),
            "map50": float(metrics[f"{split}/mAP_50"]),
            "map50_95": float(metrics[f"{split}/mAP_50_95"]),
        }

    def save_weights(self, destination: Path | str, name: str) -> None:
        """
        Guarda los pesos del modelo en la ubicación indicada.

        Args:
            destination (Path | str): Carpeta de destino de los pesos.
            name (str): Nombre del archivo de pesos, incluida su extensión .pth.

        Returns:
            None: No devuelve ningún valor.
        """
        path = Path(destination) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.model.model.state_dict(),
                "args": {
                    **vars(self.model.model.args),
                    "class_names": self.model.class_names,
                },
                "model_name": type(self.model).__name__,
                "model_config": self.model.model_config.model_dump(mode="json"),
            },
            path,
        )
