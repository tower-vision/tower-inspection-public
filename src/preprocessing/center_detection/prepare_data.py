"""Exporta recortes y centros locales para entrenar el detector de puntos."""

import hashlib
import json
import random
from math import ceil
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

from src.cropping import CropConfig, Cropper
from src.cropping.cropper import DEFAULT_CONFIG
from src.cropping.labels import TrainingCropConfig
from src.cropping.structure import load_structure_mask
from src.data.segmentation import default_masks_dir
from src.utils.config import load_config
from src.utils.images import read_image, write_image

from .split import load_center_regions


def _windows(cropper, shape, points, mask, add_cover_windows):
    windows = cropper.plan(shape, mask).windows
    covered = np.zeros(len(points), dtype=bool)
    candidates = []
    for window in windows:
        origin = (window.x0, window.y0)
        local = points - origin
        inside = ((local >= 0) & (local < (window.width, window.height))).all(axis=1)
        covered |= inside
        candidates.append((window, local[inside]))
    if add_cover_windows and (not covered.all() or not candidates):
        # Agregar ventanas de la grilla completa si la máscara descartó algún centro.
        for window in cropper.plan(shape).windows:
            origin = (window.x0, window.y0)
            local = points - origin
            inside = ((local >= 0) & (local < (window.width, window.height))).all(
                axis=1
            )
            if (inside & ~covered).any() or not candidates:
                covered |= inside
                candidates.append((window, local[inside]))
    if not covered.all():
        raise ValueError("La grilla de recortes no cubre todos los centros")
    return candidates


def prepare_data(
    metadata_path: Path | str,
    output_dir: Path | str,
    *,
    cropping: Path = DEFAULT_CONFIG,
    images_dir: Path | None = None,
    synthetic_data: Path | str | None = None,
    masks_dir: Path | None = None,
    validation: bool = True,
    pair_synthetic_windows: bool = False,
) -> Path:
    """Prepara recortes a escala original y devuelve su manifiesto JSONL.

    Solo train filtra por máscara y muestrea ventanas negativas. Las imágenes
    sintéticas se incorporan solamente a train. La salida se publica al terminar.
    """
    settings = load_config(cropping)
    cropper = Cropper(CropConfig(**settings["crop"]))
    training = TrainingCropConfig(**settings.get("training", {}))
    if masks_dir is None and (configured_masks := settings.get("masks_dir")):
        root = DEFAULT_CONFIG.parents[2]
        masks_dir = root / configured_masks
        if (
            images_dir is not None
            and masks_dir == root / "data/annotations/segmentation/masks"
        ):
            masks_dir = default_masks_dir(images_dir)
    jpeg_quality = settings.get("jpeg_quality", 95)
    if type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality debe estar entre 1 y 100")
    destination = Path(output_dir).resolve()
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise FileExistsError(f"La salida debe ser nueva o vacía: {destination}")

    selected_splits = ("train", "val", "test") if validation else ("train", "test")
    splits = {
        split: [
            row._replace(source="real")
            for row in load_center_regions(
                metadata_path, split, images_dir=images_dir, required=split != "test"
            )
        ]
        for split in selected_splits
    }
    if synthetic_data is not None:
        splits["train"].extend(
            row._replace(source="synthetic")
            for row in load_center_regions(synthetic_data, "train")
        )
    paths = [row.path for samples in splits.values() for row in samples]
    if len(set(paths)) != len(paths):
        raise ValueError("El dataset contiene imágenes fuente repetidas")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        manifest = "metadata_center.jsonl"
        with (staging / manifest).open("w", encoding="utf-8") as stream:
            for split, samples in splits.items():
                (staging / "images" / split).mkdir(parents=True)
                count = 0
                for path, points, ignored, tower_id, source, regions in tqdm(
                    samples, desc=f"Recortes {split}", unit="foto"
                ):
                    image = read_image(path)
                    mask = (
                        load_structure_mask(path, masks_dir)
                        if split == "train" and source == "real"
                        else None
                    )
                    try:
                        candidates = _windows(
                            cropper,
                            image.shape[:2],
                            points,
                            mask,
                            training.add_cover_windows,
                        )
                    except ValueError as exc:
                        raise ValueError(f"{path}: {exc}") from exc

                    parent_image = Path(relpath(path, destination)).as_posix()
                    identity = hashlib.sha256(str(path).encode()).hexdigest()[:16]
                    if split == "train":
                        positive = [item for item in candidates if len(item[1])]
                        negative = [item for item in candidates if not len(item[1])]
                        quota = (
                            ceil(training.neg_per_pos * len(positive))
                            if positive
                            else training.neg_min_empty
                        )
                        # En ablaciones, la carpeta cambia pero la foto/semilla no.
                        key = (
                            path.name
                            if pair_synthetic_windows and source == "synthetic"
                            else identity
                        )
                        rng = random.Random(f"{training.seed}:{key}")
                        candidates = positive + rng.sample(
                            negative, min(quota, len(negative))
                        )

                    for window, local in candidates:
                        local_ignored = ignored - (window.x0, window.y0)
                        inside = (
                            (local_ignored >= 0)
                            & (local_ignored < (window.width, window.height))
                        ).all(axis=1)
                        crop = cropper.extract(image, window)
                        relative = (
                            Path("images")
                            / split
                            / f"{identity}_x{window.x0}_y{window.y0}.jpg"
                        )
                        write_image(staging / relative, crop, jpeg_quality=jpeg_quality)
                        row = {
                            "file_name": relative.as_posix(),
                            "image_root": ".",
                            "split": split,
                            "source": source,
                            "tower_id": tower_id,
                            "width": window.output_width,
                            "height": window.output_height,
                            "parent_image": parent_image,
                            "crop_origin": [window.x0, window.y0],
                            "valid_width": window.width,
                            "valid_height": window.height,
                            "objects": {"center": local.tolist()},
                        }
                        if inside.any():
                            row["objects"]["ignore"] = local_ignored[inside].tolist()
                        if len(regions):
                            local_regions = np.clip(
                                regions - (window.x0, window.y0, window.x0, window.y0),
                                0,
                                (window.width, window.height, window.width, window.height),
                            )
                            overlaps = (local_regions[:, 2:] > local_regions[:, :2]).all(axis=1)
                            if overlaps.any():
                                row["ignore_regions_xyxy"] = local_regions[overlaps].tolist()
                        stream.write(
                            json.dumps(row, allow_nan=False, separators=(",", ":"))
                            + "\n"
                        )
                        count += 1
                if split in ("train", "val") and not count:
                    raise ValueError(f"El dataset no tiene recortes de {split}")
        staging.replace(destination)
    return destination / manifest
