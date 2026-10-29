"""Prepara el dataset YOLO: python -m src.pipelines.prepare_dataset."""

import argparse
from pathlib import Path

from src.preprocessing.export_yolo import export_yolo

ROOT = Path(__file__).resolve().parents[2]
SPLIT_TOWERS = {
    "train": ["T01", "T03", "T04"],
    "val": ["T05"],
    "test": ["T02"],
}


def prepare_dataset(
    metadata_path: Path = ROOT / "artifacts" / "metadata.jsonl",
    images_dir: Path = ROOT / "data" / "raw",
    output_dir: Path = ROOT / "data" / "processed" / "yolo",
) -> Path:
    """Valida y exporta imágenes revisadas con la partición por torre acordada.

    T06 queda excluida. Se incluyen negativas confirmadas y se conservan los
    archivos originales. La salida debe ser una carpeta nueva o vacía para
    evitar mezclar versiones del dataset. Devuelve la ruta de ``data.yaml``.
    """
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(
            f"La salida debe ser una carpeta nueva o vacía: {output_dir}"
        )

    return export_yolo(
        metadata_path=str(metadata_path),
        images_dir=str(images_dir),
        split_towers=SPLIT_TOWERS,
        output_dir=str(output_dir),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "artifacts" / "metadata.jsonl",
        help="Inventario JSONL (por defecto: artifacts/metadata.jsonl).",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=ROOT / "data" / "raw",
        help="Raíz de imágenes (por defecto: data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "yolo",
        help="Carpeta de salida nueva o vacía (por defecto: data/processed/yolo).",
    )
    args = parser.parse_args()

    try:
        yaml_path = prepare_dataset(args.metadata, args.images, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset: {exc}\n")

    print(f"Dataset preparado. Configuración YOLO: {yaml_path}")


if __name__ == "__main__":
    main()
