from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rfdetr
import torch

from src.utils.images import read_image

from .base import BaseSegmenter, StructureMask


class RFDETRSegmenter(BaseSegmenter):
    def __init__(self, model: Path | str = "rfdetr-seg-medium", **kwargs: Any):
        """
        Inicializa el modelo RF-DETR a partir de una variante o un checkpoint.

        Args:
            model (Path | str): Alias de la variante RF-DETR o ruta al checkpoint local.
            **kwargs (Any): Opciones del constructor, como device o resolution.

        Returns:
            None: No devuelve ningún valor.
        """

        variants = {
            "rfdetr-seg-nano": rfdetr.RFDETRSegNano,
            "rfdetr-seg-small": rfdetr.RFDETRSegSmall,
            "rfdetr-seg-medium": rfdetr.RFDETRSegMedium,
            "rfdetr-seg-large": rfdetr.RFDETRSegLarge,
            "rfdetr-seg-xlarge": rfdetr.RFDETRSegXLarge,
            "rfdetr-seg-2xlarge": rfdetr.RFDETRSeg2XLarge,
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
    ) -> list[StructureMask]:
        """
        Predice los objetos presentes en una imagen.

        Args:
            image (Path | str): Ruta a la imagen que se procesará.
            confidence (float): Umbral mínimo de confianza de las predicciones.
            **kwargs (Any): Opciones adicionales de inferencia, como shape o antialias.

        Returns:
            list[StructureMask]: Polígonos (x, y) en píxeles, confianza y clase; lista
                vacía si no hay máscaras.
        """
        image = image if isinstance(image, np.ndarray) else read_image(Path(image))
        if "imgsz" in kwargs:
            size = kwargs.pop("imgsz")
            kwargs["shape"] = (size, size)
        result = self.model.predict(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            threshold=confidence,
            **kwargs,
        )
        if result.mask is None:
            return []
        masks = []
        for mask, score, class_id in zip(
            result.mask,
            result.confidence,
            result.class_id,
        ):
            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            masks.extend(
                StructureMask(
                    polygon=[(float(x), float(y)) for x, y in contour.reshape(-1, 2)],
                    confidence=float(score),
                    class_id=int(class_id),
                )
                for contour in contours
                if len(contour) >= 3
            )
        return masks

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
            dict[str, float]: Precisión, recall, mAP50 y mAP50-95 de las máscaras, con
                las claves precision, recall, map50 y map50_95.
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
            "map50": float(metrics[f"{split}/segm_mAP_50"]),
            "map50_95": float(metrics[f"{split}/segm_mAP_50_95"]),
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
