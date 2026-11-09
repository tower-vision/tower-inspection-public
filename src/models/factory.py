from pathlib import Path

from .base import BaseModel
from .detection.yolo import YOLODetector
from .segmentation.yolo import YOLOSegmenter


def create_model(
    model_name: str,
    weights: Path | str,
) -> BaseModel:

    """
    Crea un modelo de detección o segmentación con los pesos indicados.

    Lanza ValueError si el nombre no corresponde a un modelo disponible.

    Args:
        model_name (str): Tipo de modelo: yolo-det o yolo-detector para detección; yolo-
            seg o yolo-segmenter para segmentación.
        weights (Path | str): Ruta o nombre de los pesos iniciales del modelo.

    Returns:
        BaseModel: Detector o segmentador YOLO inicializado.
    """
    if model_name in ("yolo-det", "yolo-detector"):
        return YOLODetector(weights)

    if model_name in ("yolo-seg", "yolo-segmenter"):
        return YOLOSegmenter(weights)

    raise ValueError(f"Modelo desconocido: {model_name}")
