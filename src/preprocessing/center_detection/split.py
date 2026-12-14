"""Empareja las fotos con sus centros según la partición del manifiesto."""

import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from config.dataset import CENTER_METADATA, EXCLUDED_TOWERS
from src.labeling.centers.storage import read_label_reviews


class CenterAnnotation(NamedTuple):
    path: Path
    points: np.ndarray
    ignored: np.ndarray
    tower_id: str | None
    source: str
    ignore_regions: np.ndarray


def load_center_split(
    data: Path | str,
    split: str,
    *,
    images_dir: Path | None = None,
    required: bool = True,
) -> list[tuple[Path, np.ndarray]]:
    """Devuelve los pares de foto y centros de una partición."""
    return [
        (path, points)
        for path, points, _ in load_center_samples(
            data, split, images_dir=images_dir, required=required
        )
    ]


def load_center_samples(
    data: Path | str,
    split: str,
    *,
    images_dir: Path | None = None,
    required: bool = True,
) -> list[tuple[Path, np.ndarray, str | None]]:
    """Carga las fotos, los centros XY y las torres de una partición del JSONL."""
    return [
        (path, points, tower_id)
        for path, points, tower_id, _ in load_center_samples_with_source(
            data, split, images_dir=images_dir, required=required
        )
    ]


def load_center_samples_with_source(
    data: Path | str,
    split: str,
    *,
    images_dir: Path | None = None,
    required: bool = True,
) -> list[tuple[Path, np.ndarray, str | None, str]]:
    """Carga las fotos, los centros confirmados, las torres y el origen."""
    return [
        (path, points, tower_id, source)
        for path, points, _, tower_id, source in load_center_annotations(
            data, split, images_dir=images_dir, required=required
        )
    ]


def _read_points(values, label: str, width: int, height: int) -> np.ndarray:
    if not isinstance(values, list) or any(
        not isinstance(point, list)
        or len(point) != 2
        or any(type(coord) not in (int, float) for coord in point)
        for point in values
    ):
        raise ValueError(f"objects.{label} debe ser una lista de puntos [x, y]")
    points = np.asarray(values, dtype=float).reshape(-1, 2)
    if not ((points >= 0) & (points < (width, height))).all():
        raise ValueError(f"objects.{label} contiene puntos fuera de la imagen")
    return points


def load_center_annotations(
    data: Path | str,
    split: str,
    *,
    images_dir: Path | None = None,
    required: bool = True,
) -> list[tuple[Path, np.ndarray, np.ndarray, str | None, str]]:
    return [
        (row.path, row.points, row.ignored, row.tower_id, row.source)
        for row in load_center_regions(data, split, images_dir=images_dir, required=required)
    ]


def _center_rows(manifest, split):
    if manifest.resolve() == CENTER_METADATA:
        for number, (row, status) in enumerate(read_label_reviews(manifest), start=1):
            if split == "test" or status == "reviewed":
                yield number, row
        return

    with manifest.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                yield number, json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Registro inválido en {manifest}:{number}: {exc}") from exc


def load_center_regions(
    data: Path | str,
    split: str,
    *,
    images_dir: Path | None = None,
    required: bool = True,
) -> list[CenterAnnotation]:
    """Carga los centros confirmados, dudosos y el origen de cada imagen.

    Usa el split registrado en el manifiesto y excluye las torres configuradas.
    En el inventario vigente, Train y Val solo incluyen fotos revisadas.
    Resuelve las rutas respecto de image_root, salvo que se indique images_dir.
    Rechaza imágenes faltantes o repetidas y centros fuera de sus dimensiones.
    Los registros anteriores al campo source se consideran reales.
    """
    splits = {"train", "val", "test"}
    if split not in splits:
        raise ValueError("split debe ser train, val o test")

    manifest = Path(data)
    samples = {}
    for line_number, row in _center_rows(manifest, split):
        location = f"{manifest}:{line_number}"
        try:
            if row["split"] not in splits:
                raise ValueError("split debe ser train, val o test")
            if row["split"] != split:
                continue

            root = Path(row["image_root"])
            file_name = Path(row["file_name"])
            tower_id = row.get("tower_id")
            if not tower_id:
                # Los manifiestos de recortes anteriores conservan la ruta original.
                source = Path(row.get("parent_image") or file_name)
                tower_id = next(
                    (
                        part for part in reversed(source.parent.parts)
                        if re.fullmatch(r"T\d+", part)
                    ),
                    None,
                )
            if tower_id in EXCLUDED_TOWERS:
                continue

            if (
                root.is_absolute()
                or file_name.is_absolute()
                or (not file_name.parts or ".." in file_name.parts)
            ):
                raise ValueError("image_root y file_name deben ser rutas relativas")
            image_root = (
                manifest.parent / root if images_dir is None else Path(images_dir)
            )
            image = (image_root / file_name).resolve()
            if image in samples:
                raise ValueError(f"imagen duplicada: {image}")

            width, height = row["width"], row["height"]
            if any(type(size) is not int or size <= 0 for size in (width, height)):
                raise ValueError("width y height deben ser enteros positivos")
            objects = row["objects"]
            points = _read_points(objects["center"], "center", width, height)
            ignored = _read_points(objects.get("ignore", []), "ignore", width, height)
            boxes = row.get("ignore_regions_xyxy", [])
            if not isinstance(boxes, list) or any(
                not isinstance(box, list)
                or len(box) != 4
                or any(type(coord) not in (int, float) for coord in box)
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
                for box in boxes
            ):
                raise ValueError("ignore_regions_xyxy contiene rectángulos inválidos")
            regions = np.asarray(boxes, dtype=float).reshape(-1, 4)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Registro inválido en {location}: {exc}") from exc

        if not image.is_file():
            raise FileNotFoundError(
                f"No se encontró la imagen de {location}: {image}"
            )
        samples[image] = CenterAnnotation(
            image, points, ignored, tower_id, row.get("source", "real"), regions
        )

    if required and not samples:
        raise ValueError(f"{manifest} no contiene imágenes para el split {split!r}")
    return list(samples.values())
