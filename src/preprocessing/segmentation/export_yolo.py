"""Exporta fotos y máscaras como un dataset YOLO de segmentación."""

from os.path import relpath
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import yaml
from PIL import Image
from tqdm import tqdm

from .convert_sam2yolo import convert_masks
from .split import split_data


def export_yolo(
    masks_dir: Path,
    images_dir: Path,
    split_towers: dict,
    output_dir: Path,
    image_mode: str = "symlink",
) -> Path:
    """Genera images/, labels/ y data.yaml con la clase structure."""
    output_dir = Path(output_dir).resolve()
    if image_mode not in {"symlink", "copy"}:
        raise ValueError("image_mode debe ser 'symlink' o 'copy'.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida debe ser nueva o vacía: {output_dir}")

    splits = split_data(masks_dir, images_dir, split_towers)
    for split, records in splits.items():
        for record in tqdm(records, desc=f"Validando {split}", unit="imagen"):
            with Image.open(record["image"]) as photo:
                with Image.open(record["mask"]) as mask:
                    if photo.size != mask.size:
                        raise ValueError(
                            f"Foto y máscara de distinto tamaño: {mask.filename}"
                        )

    with TemporaryDirectory() as temp_dir:
        for split, records in splits.items():
            for tower in split_towers[split]:
                group = [r for r in records if r["tower"] == tower]
                if not group:
                    continue
                labels = Path(temp_dir) / tower
                convert_masks([r["mask"] for r in group], labels)
                photos_out = output_dir / "images" / split / tower
                labels_out = output_dir / "labels" / split / tower
                photos_out.mkdir(parents=True)
                labels_out.mkdir(parents=True)

                for record in tqdm(
                    group, desc=f"Exportando {split}/{tower}", unit="imagen"
                ):
                    photo, mask = record["image"], record["mask"]
                    destination = photos_out / photo.name
                    if image_mode == "copy":
                        copy2(photo, destination)
                    else:
                        destination.symlink_to(relpath(photo.resolve(), photos_out))
                    copy2(labels / f"{mask.stem}.txt", labels_out / f"{photo.stem}.txt")

    config = {
        "path": str(output_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "structure"},
    }
    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return yaml_path
