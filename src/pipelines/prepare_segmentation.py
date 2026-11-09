"""Preparación del dataset de segmentación con el reparto de torres del proyecto."""

from pathlib import Path

from config.dataset import SPLIT_TOWERS
from src.preprocessing.segmentation import export_yolo


def prepare_segmentation(
    masks_dir: Path,
    images_dir: Path,
    output_dir: Path,
    image_mode: str = "symlink",
) -> Path:
    """Convierte máscaras SAM, divide por torre y devuelve el data.yaml."""
    return export_yolo(masks_dir, images_dir, SPLIT_TOWERS, output_dir, image_mode)
