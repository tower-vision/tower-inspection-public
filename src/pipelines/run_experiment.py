from pathlib import Path

from src.data.huggingface import download_dataset
from src.utils.config import load_config

from .prepare_crops import prepare_crops_from_config
from .prepare_detection import prepare_detection
from .prepare_segmentation import prepare_segmentation
from .train import train

ROOT = Path(__file__).resolve().parents[2]


def run_experiment(
    model_name: str,
    weights: Path | str,
    images_dir: Path,
    output_dir: Path,
    config: dict,
    device: str,
    metadata_path: Path = Path("data/annotations/detection/metadata.jsonl"),
    masks_dir: Path | None = None,
    download: bool = False,
    repo_id: str = "tower-vision/tower-data",
    revision: str | None = None,
) -> Path:
    """
    Prepara el dataset del experimento y entrena el modelo.

    La descarga se escribe bajo images_dir, conservando las rutas remotas. metadata_path
    y masks_dir deben apuntar a las anotaciones locales que se usarán.

    Args:
        model_name (str): Nombre del modelo de detección o segmentación aceptado por
            create_model.
        weights (Path | str): Ruta o nombre de los pesos iniciales del modelo.
        images_dir (Path): Raíz de las imágenes; también es el destino de una descarga
            opcional.
        output_dir (Path): Carpeta nueva o vacía para el dataset preparado.
        config (dict): Parámetros de entrenamiento. task debe ser detection o
            segmentation; data se reemplaza por el YAML generado.
        device (str): Dispositivo de entrenamiento, por ejemplo, cpu, mps o 0.
        metadata_path (Path): Inventario JSONL usado cuando task es detection.
        masks_dir (Path | None): Reemplaza la raíz de máscaras del YAML de recortes;
            en segmentación usa data/annotations/segmentation/masks si es None.
        download (bool): Si es True, descarga el dataset completo antes de prepararlo.
        repo_id (str): Repositorio de Hugging Face que se usa si download es True.
        revision (str | None): Rama, etiqueta o commit del dataset a descargar.

    config.cropping apunta al YAML de recortes; null conserva la referencia de fotos
    completas. Entrenamiento y evaluación trabajan sobre los recortes exportados.

    Returns:
        Path: Ruta al mejor checkpoint del entrenamiento.
    """
    config = config.copy()
    cropping = config.pop("cropping", None)
    task = config.get("task")
    if task not in {"detection", "segmentation"}:
        raise ValueError("task debe ser 'detection' o 'segmentation'.")

    if download:
        download_dataset(repo_id=repo_id, output_dir=images_dir, revision=revision)

    if task == "detection":
        if cropping:
            crop_settings = load_config(ROOT / Path(cropping))["crop"]
            if config.get("imgsz", 1024) != crop_settings["window"]:
                raise ValueError(
                    "imgsz debe coincidir con crop.window para conservar detalle."
                )
            data = prepare_crops_from_config(
                ROOT / Path(cropping),
                metadata_path=metadata_path,
                images_dir=images_dir,
                output_dir=output_dir,
                **({"masks_dir": masks_dir} if masks_dir is not None else {}),
            )
            for split in ("train", "val"):
                if not any((output_dir / "images" / split).glob("*.jpg")):
                    raise ValueError(f"El dataset no tiene recortes de {split}.")
        else:
            data = prepare_detection(metadata_path, images_dir, output_dir)
    else:
        data = prepare_segmentation(
            masks_dir or ROOT / "data/annotations/segmentation/masks",
            images_dir,
            output_dir,
        )

    best = train(
        model_name=model_name,
        weights=weights,
        config={**config, "data": str(data)},
        device=device,
    )
    return best
