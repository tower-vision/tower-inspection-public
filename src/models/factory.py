from pathlib import Path
from typing import Literal

import torch
from torchvision.models import ResNet18_Weights

from . import (
    BaseModel,
    CenterVotingDetector,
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
    backbone_mode: Literal["frozen", "layer4", "all"] | None = None,
) -> BaseModel:
    """
    Crea un modelo de detección o segmentación con los pesos indicados.

    Lanza ValueError si el nombre no corresponde a un modelo disponible.

    Args:
        model_name (str): yolo-det o rfdetr-det para cajas, center-voting para
            centros y yolo-seg o rfdetr-seg para segmentación.
        weights (Path | str): Ruta o alias de pesos. center-voting admite
            "imagenet", "none" y checkpoints de CenterVotingDetector.save_weights().
        device (str | None): Dispositivo inicial para RF-DETR y center-voting.
        backbone_mode: Bloques entrenables de la ResNet18 de center-voting.

    Returns:
        BaseModel: Detector o segmentador inicializado.
    """
    options = {}
    if device is not None:
        options["device"] = f"cuda:{device}" if str(device).isdigit() else device

    if model_name in ("center-voting", "center-voting-det", "center-voting-detector"):
        model = CenterVotingDetector(
            weights=ResNet18_Weights.DEFAULT if weights == "imagenet" else None,
            backbone_mode=backbone_mode,
        )
        if weights not in ("imagenet", "none"):
            state_dict = torch.load(weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
        if device is not None:
            model.to(options["device"])
        return model

    if backbone_mode is not None:
        raise ValueError("backbone_mode solo se usa con center-voting")

    if model_name in ("rfdetr-det", "rfdetr-detector"):
        return RFDETRDetector(weights, **options)

    if model_name in ("rfdetr-seg", "rfdetr-segmenter", "rfdetr-segmentor"):
        return RFDETRSegmenter(weights, **options)

    if model_name in ("yolo-det", "yolo-detector"):
        return YOLODetector(weights)

    if model_name in ("yolo-seg", "yolo-segmenter"):
        return YOLOSegmenter(weights)

    raise ValueError(f"Modelo desconocido: {model_name}")
