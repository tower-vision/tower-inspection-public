"""Localización y validación del dataset de segmentación revisado."""

import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
SEGMENTATION_FORMAT = "foreground_tower_segmentation_v1"
REVIEWED_FORMATS = {SEGMENTATION_FORMAT, "foreground_tower_outlines_v1"}


def default_masks_dir(images_dir: Path) -> Path:
    """Usa el bundle descargado junto a las fotos o el bundle local del proyecto."""
    downloaded = Path(images_dir) / "annotations/segmentation/masks"
    if downloaded.is_dir():
        return downloaded
    return ROOT / "data/annotations/segmentation/masks"


def validate_bundle(bundle: Path) -> set[Path] | None:
    """Comprueba todos los hashes antes de sincronizar un bundle revisado.

    Devuelve las rutas relativas de máscaras y etiquetas. Un manifiesto antiguo
    sin el formato revisado no activa la sincronización.
    """
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") not in REVIEWED_FORMATS:
        return None
    rows = manifest.get("images")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Manifiesto de segmentación vacío o inválido: {manifest_path}")
    expected = set()
    identities = set()
    for row in rows:
        relative = PurePosixPath(row["mask"])
        if len(relative.parts) != 2 or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Ruta de máscara inválida: {relative}")
        identity = (relative.parent.name, Path(relative.stem).stem)
        if identity in identities:
            raise ValueError(f"Varias máscaras para la misma foto: {relative}")
        identities.add(identity)
        for directory, relative_file, key in (
            ("masks", relative, "mask_sha256"),
            ("labels", relative.with_suffix(".txt"), "label_sha256"),
        ):
            name = Path(directory) / relative_file
            path = bundle / name
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != row[key]
            ):
                raise ValueError(f"Falta o cambió un archivo de segmentación: {path}")
            expected.add(name)
    return expected
