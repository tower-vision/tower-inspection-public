"""Selección y enlace de fotografías originales sin recodificación."""

import hashlib
import logging
import re
from collections.abc import Callable
from os.path import relpath
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DERIVED_DIRECTORIES = {"crops", "crop", "masks", "labels", ".cache"}
DERIVED_PREFIXES = ("camera_crop__", "video_frame__", "crop__", "mask__")


def read_image(path: Path):
    """Lee BGR sin orientación EXIF: la misma matriz usada por las anotaciones."""
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise OSError(f"No se pudo leer la imagen: {path}")
    return image


def write_image(path: Path, image, jpeg_quality=95) -> None:
    """Escribe una imagen y comprueba el resultado de OpenCV."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if path.suffix.lower() in {".jpg", ".jpeg"} else []
    if not cv2.imwrite(str(path), image, options):
        raise OSError(f"No se pudo guardar la imagen: {path}")


def prepare_images(
    image_dirs: list[Path],
    images_dir: Path,
    max_images: int | None = None,
    skip: Callable[[Path], str | None] | None = None,
) -> dict[str, Any]:
    """
    Enlaza fotografías originales únicas y genera su inventario.

    Deduplica archivos completos por SHA-256, incluso entre carpetas. Excluye
    directorios y prefijos conocidos de derivados, recortes, extensiones no admitidas e
    imágenes ilegibles. Conserva el orden por nombre original y antepone índices para
    evitar colisiones. Los originales deben permanecer en su ubicación para que los
    enlaces sigan funcionando.

    Args:
        image_dirs (list[Path]): Carpetas de entrada que se recorren recursivamente.
        images_dir (Path): Carpeta nueva o vacía, fuera de las entradas, donde se crean
            enlaces relativos.
        max_images (int | None): Máximo positivo de fotos tras validar y deduplicar;
            None selecciona todas.
        skip (Callable[[Path], str | None] | None): Filtro opcional que devuelve el
            motivo para excluir una foto válida o None para conservarla.

    Returns:
        dict[str, Any]: Inventario con conteos, fotos seleccionadas (origen, hash,
            dimensiones y nombre del enlace), duplicados y exclusiones con su motivo.
    """
    if max_images is not None and (type(max_images) is not int or max_images < 1):
        raise ValueError("max_images debe ser un entero positivo o null.")
    roots = sorted({Path(folder).resolve() for folder in image_dirs})
    if not roots:
        raise ValueError("Se necesita al menos una carpeta de imágenes.")
    images_dir = Path(images_dir).resolve()
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(f"No existe la carpeta de imágenes: {root}")
        if images_dir.is_relative_to(root):
            raise ValueError("La carpeta de trabajo debe quedar fuera de la entrada.")
    if images_dir.exists() and (not images_dir.is_dir() or any(images_dir.iterdir())):
        raise FileExistsError(
            f"La carpeta de imágenes debe ser nueva o vacía: {images_dir}"
        )

    candidates: set[Path] = set()
    excluded = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path in candidates:
                continue
            candidates.add(path)
    photos = []
    duplicates = []
    by_hash: dict[str, Path] = {}
    # El nombre original conserva el orden habitual de las tomas del dron.
    for path in sorted(candidates, key=lambda p: (p.name.casefold(), str(p))):
        parts = {
            part.lower()
            for root in roots
            if path.is_relative_to(root)
            for part in path.relative_to(root).parts[:-1]
        }
        if (
            parts & DERIVED_DIRECTORIES
            or path.name.lower().startswith(DERIVED_PREFIXES)
            or re.search(r"_x\d+_y\d+$", path.stem, re.IGNORECASE)
        ):
            excluded.append({"source": str(path), "reason": "derived_image"})
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            excluded.append({"source": str(path), "reason": "unsupported_extension"})
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            logging.warning("Imagen inválida %s: %s", path, exc)
            excluded.append({"source": str(path), "reason": f"invalid_image: {exc}"})
            continue
        reason = skip(path) if skip is not None else None
        if reason is not None:
            excluded.append({"source": str(path), "reason": reason})
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in by_hash:
            duplicates.append(
                {"source": str(path), "duplicate_of": str(by_hash[digest])}
            )
            continue
        by_hash[digest] = path
        photos.append(
            {"source": str(path), "sha256": digest, "width": width, "height": height}
        )

    selected = photos if max_images is None else photos[:max_images]
    if not selected:
        raise ValueError(
            "No hay imágenes válidas después de excluir derivados y duplicados."
        )
    for photo in photos[len(selected):]:
        excluded.append({"source": photo["source"], "reason": "max_images"})
    images_dir.mkdir(parents=True, exist_ok=True)
    for index, photo in enumerate(selected):
        source = Path(photo["source"])
        # El índice evita colisiones incluso en sistemas sin distinción de mayúsculas.
        photo["name"] = f"{index:06d}__{source.name}"
        (images_dir / photo["name"]).symlink_to(relpath(source, start=images_dir))

    return {
        "num_candidates": len(candidates),
        "num_unique_images": len(photos),
        "num_selected_images": len(selected),
        "num_duplicates": len(duplicates),
        "num_excluded": len(excluded),
        "images": selected,
        "duplicates": duplicates,
        "excluded": excluded,
    }
