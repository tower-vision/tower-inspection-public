"""Convierte máscaras SAM a polígonos YOLO de una clase."""

from logging import WARNING
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from tqdm import tqdm
from ultralytics.data.converter import convert_segment_masks_to_yolo_seg
from ultralytics.utils import LOGGER

MASK_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def convert_masks(mask_paths: list[Path], output_dir: Path) -> None:
    """
    Convierte máscaras binarias SAM a polígonos YOLO de una clase.

    Los polígonos no conservan huecos interiores. Usa la clase 0 y restaura el nivel del
    logger de Ultralytics al finalizar, incluso si falla la conversión.

    Args:
        mask_paths (list[Path]): Máscaras a convertir; todo píxel mayor que cero es
            primer plano.
        output_dir (Path): Carpeta donde el conversor escribe un TXT por máscara.

    Returns:
        None: No devuelve ningún valor.
    """
    previous_level = LOGGER.level
    LOGGER.setLevel(WARNING)
    try:
        for path in tqdm(mask_paths, desc="Convirtiendo máscaras", unit="imagen"):
            with TemporaryDirectory() as temp_dir:
                with Image.open(path) as image:
                    mask = image.convert("L").point(lambda pixel: int(pixel > 0))
                    mask.save(Path(temp_dir) / f"{path.stem}.png")
                convert_segment_masks_to_yolo_seg(
                    masks_dir=temp_dir, output_dir=str(output_dir), classes=1
                )
    finally:
        LOGGER.setLevel(previous_level)


def convert(source_dir: Path, output_dir: Path) -> None:
    """
    Convierte carpetas de máscaras por torre a carpetas de etiquetas TXT.

    Procesa máscaras PNG, JPG y JPEG. Lanza FileNotFoundError si falta la entrada y
    FileExistsError si la salida contiene archivos.

    Args:
        source_dir (Path): Carpeta existente con una subcarpeta de máscaras por torre.
        output_dir (Path): Carpeta nueva o vacía donde se conserva la organización por
            torre.

    Returns:
        None: No devuelve ningún valor.
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de máscaras: {source_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida debe ser nueva o vacía: {output_dir}")

    for tower in sorted(source_dir.iterdir()):
        if tower.is_dir():
            masks = sorted(
                p
                for p in tower.iterdir()
                if p.is_file() and p.suffix.lower() in MASK_EXTENSIONS
            )
            if masks:
                convert_masks(masks, output_dir / tower.name)
