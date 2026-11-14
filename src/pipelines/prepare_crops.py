"""Prepara recortes SAHI y etiquetas YOLO conservando las reglas de entrenamiento."""

import csv
import hashlib
from pathlib import Path

import yaml
from tqdm import tqdm

from config.dataset import SPLIT_TOWERS
from src.data.segmentation import default_masks_dir
from src.cropping import CropConfig, Cropper
from src.cropping.cropper import DEFAULT_CONFIG
from src.cropping.geometry import xywh_to_xyxy
from src.cropping.labels import (
    TrainingCropConfig,
    load_annotations,
    select_records,
    training_candidates,
    window_labels,
)
from src.cropping.structure import load_structure_mask
from src.utils.config import load_config
from src.utils.images import read_image, write_image

ROOT = Path(__file__).resolve().parents[2]


def _write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _export_crops(
    record, images_dir, masks_dir, output_dir, cropper, training, jpeg_quality
):
    """Carga una foto y exporta sus recortes y etiquetas; entrega filas para el CSV."""
    relative = Path(record["file_name"])
    image_path = (images_dir / relative).resolve()
    if not image_path.is_relative_to(images_dir):
        raise ValueError(f"La imagen sale de la raíz: {relative}")
    image = read_image(image_path)
    if image.shape[:2] != (record["height"], record["width"]):
        raise ValueError(f"Dimensiones distintas a las anotadas: {relative}")
    boxes = [xywh_to_xyxy(b) for b in record["objects"]["bbox"]]
    mask = load_structure_mask(relative, masks_dir, record["tower_id"])
    plan = cropper.plan(image.shape[:2], mask)
    split = record["split"]
    if split == "train":
        candidates = training_candidates(
            boxes,
            plan,
            image.shape[:2],
            training,
            str(relative),
        )
    else:
        candidates = [
            dict(
                window=w,
                lines=window_labels(boxes, w, include_partial=True)[0],
                drop_reason="",
            )
            for w in plan.windows
        ]
    identity = hashlib.sha256(str(relative).encode()).hexdigest()[:12]
    prefix = f"{record['tower_id']}_{relative.stem[:60]}_{identity}"
    for candidate in candidates:
        w = candidate["window"]
        crop_id = f"{prefix}_x{w.x0}_y{w.y0}"
        if not candidate["drop_reason"]:
            write_image(
                output_dir / "images" / split / f"{crop_id}.jpg",
                cropper.extract(image, w),
                jpeg_quality,
            )
            (output_dir / "labels" / split / f"{crop_id}.txt").write_text(
                "".join(line + "\n" for line in candidate["lines"]),
                encoding="utf-8",
            )
        yield dict(
            crop_id=crop_id,
            parent_image=str(relative),
            split=split,
            kept=not candidate["drop_reason"],
            drop_reason=candidate["drop_reason"],
            n_boxes=len(candidate["lines"]),
            mask_status=plan.mask_status,
            x0=w.x0,
            y0=w.y0,
            width=w.width,
            height=w.height,
            output_width=w.output_width,
            output_height=w.output_height,
        )


def prepare_crops(
    metadata_path: Path,
    images_dir: Path,
    output_dir: Path,
    review_path: Path | None = None,
    masks_dir: Path | None = None,
    crop_config: CropConfig | None = None,
    training_config: TrainingCropConfig | None = None,
    split_towers: dict[str, list[str]] | None = None,
    tower: str | None = None,
    limit: int | None = None,
    jpeg_quality: int = 95,
) -> Path:
    """Selecciona fotos revisadas, exporta recortes y escribe el dataset YOLO.

    La salida debe ser nueva o vacía. data.yaml se escribe solo al terminar.
    Las reglas de etiquetas y negativos se aplican al exportar cada foto.
    """
    cropper = Cropper(crop_config)
    training = training_config or TrainingCropConfig(
        **load_config(DEFAULT_CONFIG)["training"]
    )
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit debe ser positivo o null.")
    if type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality debe estar entre 1 y 100.")
    images_dir, output_dir = Path(images_dir).resolve(), Path(output_dir).resolve()
    if not images_dir.is_dir():
        raise NotADirectoryError(images_dir)
    if output_dir.is_relative_to(images_dir) or images_dir.is_relative_to(output_dir):
        raise ValueError("La salida y los originales no deben contenerse.")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"La salida debe ser nueva o vacía: {output_dir}")
    annotations = load_annotations(metadata_path, review_path)
    splits = SPLIT_TOWERS if split_towers is None else split_towers
    records, skipped = select_records(annotations, splits)
    if tower:
        records = [r for r in records if r["tower_id"] == tower]
    if limit:
        records = records[:limit]
    if not records:
        raise ValueError("No hay imágenes revisadas para la selección indicada.")
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True)
        (output_dir / "labels" / split).mkdir(parents=True)
    rows = []
    for record in tqdm(records, desc="Generando recortes", unit="foto"):
        rows.extend(
            _export_crops(
                record,
                images_dir,
                masks_dir,
                output_dir,
                cropper,
                training,
                jpeg_quality,
            )
        )
    metadata = output_dir / "metadata"
    metadata.mkdir()
    (metadata / "crop.yaml").write_text(
        yaml.safe_dump({"crop": vars(cropper.config)}, sort_keys=False),
        encoding="utf-8",
    )
    _write_csv(metadata / "crops.csv", rows, list(rows[0]))
    _write_csv(metadata / "skipped.csv", skipped, ["file_name", "reason"])
    data = dict(
        path=str(output_dir),
        train="images/train",
        val="images/val",
        test="images/test",
        names={0: "coating_loss"},
    )
    data_path = output_dir / "data.yaml"
    data_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return data_path


def prepare_crops_from_config(config_path: Path = DEFAULT_CONFIG, **overrides) -> Path:
    """Las rutas del YAML se resuelven desde la raíz del proyecto."""
    config = load_config(config_path)
    crop = CropConfig(**config.pop("crop"))
    training = TrainingCropConfig(**config.pop("training"))
    for key in (
        "metadata_path",
        "images_dir",
        "output_dir",
        "review_path",
        "masks_dir",
    ):
        if config.get(key) is not None:
            config[key] = ROOT / Path(config[key])
    config.update(overrides)
    if config.get("masks_dir") == ROOT / "data/annotations/segmentation/masks":
        config["masks_dir"] = default_masks_dir(config["images_dir"])
    return prepare_crops(**config, crop_config=crop, training_config=training)
