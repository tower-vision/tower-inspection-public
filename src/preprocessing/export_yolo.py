"""Exportación de imágenes revisadas y anotaciones al formato YOLO."""

from pathlib import Path
from shutil import copy2
import yaml
from tqdm import tqdm

from .split import split_data
from .validate import validate_metadata

ROOT = Path(__file__).resolve().parents[2]


def export_yolo(
    metadata_path: str,
    images_dir: str,
    split_towers: dict[str, list[str]],
    output_dir: str,
) -> Path:

    # Evitar configuraciones incorrectas o una misma torre en varios conjuntos.
    if set(split_towers) != {"train", "val", "test"}:
        raise ValueError("split_towers debe tener train, val y test.")

    images_dir = Path(images_dir).resolve()
    output_dir = Path(output_dir).resolve()

    report = validate_metadata(metadata_path, str(images_dir))

    if not report["valid"]:
        raise ValueError(f"Metadatos inválidos: {report['errors']}")

    splits = split_data(metadata_path, split_towers)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Una sola barra cuenta las imágenes revisadas de todos los splits.
    total = sum(
        record["status"] == "reviewed"
        for records in splits.values()
        for record in records
    )
    with tqdm(total=total, desc="Exportando imágenes", unit="imagen") as progress:
        for split_name, records in splits.items():
            images_output = output_dir / "images" / split_name
            labels_output = output_dir / "labels" / split_name
            images_output.mkdir(parents=True)
            labels_output.mkdir(parents=True)

            for record in records:
                if record["status"] != "reviewed":
                    continue

                # Conservar las subcarpetas de file_name.
                relative_path = Path(record["file_name"])
                image_path = images_output / relative_path
                label_path = labels_output / relative_path.with_suffix(".txt")

                image_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.parent.mkdir(parents=True, exist_ok=True)

                copy2(images_dir / relative_path, image_path)

                image_width = record["width"]
                image_height = record["height"]
                lines = []

                for x, y, box_width, box_height in record["objects"]["bbox"]:
                    center_x = (x + box_width / 2) / image_width
                    center_y = (y + box_height / 2) / image_height
                    width = box_width / image_width
                    height = box_height / image_height

                    lines.append(
                        f"0 {center_x:.8f} {center_y:.8f} " f"{width:.8f} {height:.8f}\n"
                    )

                # Sin cajas, se crea un .txt vacío: negativa confirmada.
                label_path.write_text("".join(lines), encoding="utf-8")
                progress.update(1)

    config = {
        "path": str(output_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "coating_loss"},
    }

    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return yaml_path
