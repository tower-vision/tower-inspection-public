from pathlib import Path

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
    model = create_model(model_name, weights, device=device)
    config = config.copy()
    config.pop("task", None)
    config.pop("cropping", None)
    return model.train(config, device)
