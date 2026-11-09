from pathlib import Path

from src.data.huggingface import download_dataset

from .prepare_detection import prepare_detection
from .prepare_segmentation import prepare_segmentation
from .train import train


def run_experiment(
    model_name: str,
    weights: Path | str,
    images_dir: Path,
    output_dir: Path,
    config: dict,
    device: str,
    metadata_path: Path = Path("data/annotations/detection/metadata.jsonl"),
    masks_dir: Path = Path("data/annotations/segmentation/masks"),
    download: bool = False,
    repo_id: str = "tower-vision/tower-data",
    revision: str | None = None,
) -> Path:
    """Prepara el dataset según config['task'] y entrena el modelo.

    task debe ser 'detection' o 'segmentation'. Detección usa metadata_path;
    segmentación usa masks_dir. Devuelve el mejor checkpoint.
    """
    task = config.get("task")
    if task not in {"detection", "segmentation"}:
        raise ValueError("task debe ser 'detection' o 'segmentation'.")

    if download:
        download_dataset(repo_id=repo_id, output_dir=images_dir, revision=revision)

    if task == "detection":
        data = prepare_detection(metadata_path, images_dir, output_dir)
    else:
        data = prepare_segmentation(masks_dir, images_dir, output_dir)

    return train(
        model_name=model_name,
        weights=weights,
        config={**config, "data": str(data)},
        device=device,
    )
