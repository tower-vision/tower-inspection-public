from pathlib import Path
from typing import Literal

import torch

from . import BaseModel


def create_model(
    model_name: str,
    weights: Path | str,
    *,
    device: str | None = None,
    backbone: str | None = None,
    backbone_mode: Literal["frozen", "layer4", "layer3", "all"] | None = None,
    gradient_checkpointing: bool | None = None,
) -> BaseModel:
    """
    Crea un modelo de detección o segmentación con los pesos indicados.

    Lanza ValueError si el nombre no corresponde a un modelo disponible.

    Args:
        model_name (str): center-voting, yolo-seg o rfdetr-seg.
        weights (Path | str): Ruta o alias de pesos. center-voting admite
            "imagenet", "none" y checkpoints de CenterVotingDetector.save_weights().
        device (str | None): Dispositivo inicial para RF-DETR y center-voting.
        backbone: resnet18 o regnet_y_1_6gf para center-voting.
        backbone_mode: Bloques entrenables del backbone de center-voting.
        gradient_checkpointing: Recalcula activaciones durante el backward de RF-DETR.

    Returns:
        BaseModel: Detector o segmentador inicializado.
    """
    options = {}
    if device is not None:
        options["device"] = f"cuda:{device}" if str(device).isdigit() else device

    is_rfdetr = model_name in ("rfdetr-seg", "rfdetr-segmenter", "rfdetr-segmentor")
    if gradient_checkpointing is not None:
        if not is_rfdetr:
            raise ValueError("gradient_checkpointing solo se usa con RF-DETR")
        options["gradient_checkpointing"] = gradient_checkpointing

    if model_name in ("center-voting", "center-voting-det", "center-voting-detector"):
        from . import CenterVotingDetector

        state_dict = None
        if weights not in ("imagenet", "none"):
            state_dict = torch.load(weights, map_location="cpu", weights_only=True)
            # Los checkpoints guardan solo tensores. El primer lateral recibe
            # 48 canales con RegNet y 64 con ResNet18.
            lateral = state_dict.get("laterals.0.weight")
            if backbone is None and lateral is not None and lateral.shape[1] == 48:
                backbone = "regnet_y_1_6gf"

        model = CenterVotingDetector(
            weights="imagenet" if weights == "imagenet" else None,
            backbone="resnet18" if backbone is None else backbone,
            backbone_mode=backbone_mode,
        )
        if state_dict is not None:
            model.load_state_dict(state_dict)
        if device is not None:
            model.to(options["device"])
        return model

    if backbone is not None:
        raise ValueError("backbone solo se usa con center-voting")
    if backbone_mode is not None:
        raise ValueError("backbone_mode solo se usa con center-voting")

    if is_rfdetr:
        from . import RFDETRSegmenter

        return RFDETRSegmenter(weights, **options)

    if model_name in ("yolo-seg", "yolo-segmenter"):
        from . import YOLOSegmenter

        return YOLOSegmenter(weights)

    raise ValueError(f"Modelo desconocido: {model_name}")
