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
    """
    Prepara el dataset YOLO de segmentación con las torres configuradas.

    Usa SPLIT_TOWERS de config/dataset.py y exporta la clase 0: structure.

    Args:
        masks_dir (Path): Carpeta de máscaras SAM organizadas por torre.
        images_dir (Path): Carpeta raíz donde se buscan las fotos correspondientes.
        output_dir (Path): Carpeta nueva o vacía donde se exportará el dataset.
        image_mode (str): symlink crea enlaces relativos a las fotos; copy copia los
            archivos.

    Returns:
        Path: Ruta absoluta al archivo data.yaml generado.
    """
    return export_yolo(masks_dir, images_dir, SPLIT_TOWERS, output_dir, image_mode)
