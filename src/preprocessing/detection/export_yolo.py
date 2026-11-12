"""Exportación de imágenes y anotaciones al formato YOLO."""

import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import yaml
from tqdm import tqdm

from src.cropping.labels import load_annotations, select_records
from .split import split_data
from .validate import validate_metadata

ROOT = Path(__file__).resolve().parents[2]


def export_yolo(
    metadata_path: str,
    images_dir: str,
    split_towers: dict[str, list[str]],
    output_dir: str,
    review_path: Path | None = None,
) -> Path:
    """
    Valida y exporta imágenes y cajas al formato YOLO de detección.

    Copia las imágenes conservando sus subcarpetas y normaliza las cajas a centro, ancho
    y alto. Una imagen revisada sin cajas produce un TXT vacío. Filtra por revisión y lanza
    ValueError si falla la validación del inventario.

    Args:
        metadata_path (str): Ruta al inventario JSONL con dimensiones y cajas en
            píxeles.
        images_dir (str): Carpeta raíz desde la que se resuelve cada file_name.
        split_towers (dict[str, list[str]]): Torres asignadas a las particiones train,
            val y test.
        output_dir (str): Carpeta donde se generan images/, labels/ y data.yaml; las
            carpetas de cada partición no deben existir.

    Returns:
        Path: Ruta absoluta al archivo data.yaml con la clase 0: coating_loss.
    """
    # Evitar configuraciones incorrectas o una misma torre en varios conjuntos.
    if set(split_towers) != {"train", "val", "test"}:
        raise ValueError("split_towers debe tener train, val y test.")

    images_dir = Path(images_dir).resolve()
    output_dir = Path(output_dir).resolve()

    records, skipped = select_records(load_annotations(Path(metadata_path), review_path), split_towers)
    if not records:
        raise ValueError("No hay imágenes revisadas en las torres seleccionadas.")
    # Reutilizar el validador sobre las fotos seleccionadas: las excluidas no
    # necesitan estar descargadas para preparar el experimento.
    with TemporaryDirectory() as temporary:
        selected = Path(temporary) / "selected.jsonl"
        selected.write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf-8")
        report = validate_metadata(str(selected), str(images_dir))
        splits = split_data(str(selected), split_towers)

    if not report["valid"]:
        raise ValueError(f"Metadatos inválidos: {report['errors']}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "selection.json").write_text(
        json.dumps(dict(records=records, skipped=skipped), indent=2), encoding="utf-8",
    )

    total = sum(len(records) for records in splits.values())
    with tqdm(total=total, desc="Exportando imágenes", unit="imagen") as progress:
        for split_name, records in splits.items():
            images_output = output_dir / "images" / split_name
            labels_output = output_dir / "labels" / split_name
            images_output.mkdir(parents=True)
            labels_output.mkdir(parents=True)

            for record in records:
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
                        f"0 {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}\n"
                    )

                # Sin cajas, se crea un .txt vacío.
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
