from pathlib import Path

from ..models.factory import create_model


def evaluate_model(
    model_name: str,
    weights: Path | str,
    data: Path,
    split: str,
    imgsz: int,
    device: str = "cpu",
) -> dict[str, float]:
    """
    Evalúa un modelo con el conjunto de datos indicado.

    Las métricas corresponden a las imágenes del dataset, incluidos los recortes.

    Args:
        model_name (str): Nombre del modelo de detección o segmentación.
        weights (Path | str): Ruta o nombre de los pesos del modelo.
        data (Path): Ruta al archivo de configuración del dataset YOLO o al
            manifiesto JSONL para center-voting.
        split (str): Partición que se evaluará, por ejemplo, "val" o "test".
        imgsz (int): Tamaño de entrada de las imágenes en píxeles.

    Returns:
        dict[str, float]: Métricas del modelo. center-voting evalúa por distancia
            entre puntos. La segmentación evalúa el solapamiento entre máscaras.
    """
    model = create_model(model_name, weights, device=device)
    return model.evaluate(data=data, split=split, imgsz=imgsz, device=device)
