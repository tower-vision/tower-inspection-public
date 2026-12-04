from pathlib import Path

import torch

from ..models.factory import create_model


def train(
    model_name: str,
    weights: Path | str,
    config: dict,
    device: str,
) -> Path:
    """
    Entrena un modelo con la configuración indicada.

    Args:
        model_name (str): Nombre del modelo de detección o segmentación.
        weights (Path | str): Ruta o nombre de los pesos iniciales del modelo.
        config (dict): Parámetros de entrenamiento del modelo.
        device (str): Dispositivo de entrenamiento, por ejemplo, "cpu" o "0".

    Returns:
        Path: Ruta al mejor checkpoint del entrenamiento.
    """
    config = config.copy()
    config.pop("task", None)
    config.pop("cropping", None)
    options = {}
    if "backbone" in config:
        options["backbone"] = config.pop("backbone")
    if "backbone_mode" in config:
        torch.manual_seed(config.get("seed", 42))
        options["backbone_mode"] = config.pop("backbone_mode")
    if "gradient_checkpointing" in config:
        options["gradient_checkpointing"] = config.pop("gradient_checkpointing")
    model = create_model(model_name, weights, device=device, **options)
    return model.train(config, device)
