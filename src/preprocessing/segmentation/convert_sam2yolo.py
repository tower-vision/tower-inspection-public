"""Convierte máscaras SAM a polígonos YOLO de una clase."""

import hashlib
import json
from logging import WARNING
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from PIL import Image
from tqdm import tqdm
from ultralytics.data.converter import convert_segment_masks_to_yolo_seg
from ultralytics.utils import LOGGER

from src.data.segmentation import REVIEWED_FORMATS

MASK_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _curated_label(path: Path, manifests: dict) -> Path | None:
    """Use reviewed vector labels only when both bundle hashes still match."""
    if len(path.parents) < 3:
        return None
    bundle = path.parents[2]
    if path.parent.parent.name != "masks":
        return None
    if bundle not in manifests:
        manifest_path = bundle / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        manifests[bundle] = (
            {row["mask"]: row for row in manifest["images"]}
            if manifest.get("format") in REVIEWED_FORMATS
            else None
        )
    records = manifests[bundle]
    if records is None:
        return None
    relative = path.relative_to(bundle / "masks")
    record = records.get(relative.as_posix())
    if record is None:
        raise ValueError(f"Máscara sin registro de contorno revisado: {path}")
    label = bundle / "labels" / relative.with_suffix(".txt")
    for file, key in ((path, "mask_sha256"), (label, "label_sha256")):
        if (
            not file.is_file()
            or hashlib.sha256(file.read_bytes()).hexdigest() != record[key]
        ):
            raise ValueError(f"Cambió un archivo del contorno revisado: {file}")
    return label


def convert_masks(mask_paths: list[Path], output_dir: Path) -> None:
    """
    Convierte máscaras binarias SAM a polígonos YOLO de una clase.

    Los polígonos no conservan huecos interiores. En un bundle de contornos revisados
    conserva sus TXT, comprobando los hashes de máscara y etiqueta del manifiesto.
    Usa la clase 0 y restaura el logger incluso si falla la conversión.

    Args:
        mask_paths (list[Path]): Máscaras a convertir; todo píxel mayor que cero es
            primer plano.
        output_dir (Path): Carpeta donde el conversor escribe un TXT por máscara.

    Returns:
        None: No devuelve ningún valor.
    """
    previous_level = LOGGER.level
    LOGGER.setLevel(WARNING)
    manifests = {}
    try:
        for path in tqdm(mask_paths, desc="Convirtiendo máscaras", unit="imagen"):
            path = Path(path)
            curated = _curated_label(path, manifests)
            if curated is not None:
                output_dir.mkdir(parents=True, exist_ok=True)
                copy2(curated, output_dir / f"{path.stem}.txt")
                continue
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
