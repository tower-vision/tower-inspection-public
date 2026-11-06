from pathlib import Path

from .prepare_dataset import prepare_dataset
from .train import train


def run_experiment(
    model_name: str,
    weights: Path | str,
    metadata_path: Path,
    images_dir: Path,
    output_dir: Path,
    config: dict,
    device: str,
    download: bool = False,
    repo_id: str = "tower-vision/tower-data",
    revision: str | None = None,
) -> Path:
    """
    Prepara el dataset y entrena el modelo.

    Args:
        model_name (str): Nombre del modelo de detección o segmentación.
        weights (Path | str): Ruta o nombre de los pesos iniciales del modelo.
        metadata_path (Path): Inventario local de imágenes y anotaciones en JSONL.
        images_dir (Path): Carpeta raíz de las imágenes originales.
        output_dir (Path): Carpeta nueva o vacía para el dataset YOLO.
        config (dict): Configuración de entrenamiento. Se usa el data.yaml
            generado sin modificar el diccionario original.
        device (str): Dispositivo de entrenamiento, por ejemplo, "cpu" o "0".
        download (bool): Si se descarga el dataset antes de prepararlo.
        repo_id (str): Repositorio del dataset en Hugging Face.
        revision (str | None): Rama, etiqueta o commit del dataset a descargar.

    Returns:
        Path: Ruta al mejor checkpoint del entrenamiento.
    """
    data = prepare_dataset(
        metadata_path=metadata_path,
        images_dir=images_dir,
        output_dir=output_dir,
        download=download,
        repo_id=repo_id,
        revision=revision,
    )

    return train(
        model_name=model_name,
        weights=weights,
        config={**config, "data": str(data)},
        device=device,
    )
