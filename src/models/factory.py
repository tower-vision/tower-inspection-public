from pathlib import Path

from . import (
    BaseModel,
    RFDETRDetector,
    RFDETRSegmenter,
    YOLODetector,
    YOLOSegmenter,
)


def create_model(
    model_name: str,
    weights: Path | str,
    *,
    device: str | None = None,
) -> BaseModel:
    """
    Crea un modelo de detección o segmentación con los pesos indicados.

    Lanza ValueError si el nombre no corresponde a un modelo disponible.

    Args:
        model_name (str): yolo-det o rfdetr-det para detección;
            yolo-seg o rfdetr-seg para segmentación.
        weights (Path | str): Ruta, nombre de pesos o variante RF-DETR.
        device (str | None): Dispositivo inicial para RF-DETR; YOLO lo recibe al ejecutar.

    Returns:
        BaseModel: Detector o segmentador inicializado.
    """
    options = {}
    if device is not None:
        options["device"] = f"cuda:{device}" if str(device).isdigit() else device

    if model_name in ("rfdetr-det", "rfdetr-detector"):
        return RFDETRDetector(weights, **options)

    if model_name in ("rfdetr-seg", "rfdetr-segmenter", "rfdetr-segmentor"):
        return RFDETRSegmenter(weights, **options)

    if model_name in ("yolo-det", "yolo-detector"):
        return YOLODetector(weights)

    if model_name in ("yolo-seg", "yolo-segmenter"):
        return YOLOSegmenter(weights)

    raise ValueError(f"Modelo desconocido: {model_name}")
