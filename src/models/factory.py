from pathlib import Path

from .base import BaseModel
from .detection.yolo import YOLODetector
from .segmentation.yolo import YOLOSegmenter


def create_model(
    model_name: str,
    weights: Path | str,
) -> BaseModel:

    if model_name in ("yolo-det", "yolo-detector"):
        return YOLODetector(weights)

    if model_name in ("yolo-seg", "yolo-segmenter"):
        return YOLOSegmenter(weights)

    raise ValueError(f"Modelo desconocido: {model_name}")
