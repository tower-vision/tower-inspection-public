r"""Valida el inventario y exporta fotos y cajas YOLO para coating_loss.
Desde la raíz, usar las rutas predeterminadas del proyecto:
    .venv/bin/python scripts/pipelines/detection/prepare_dataset.py

Elegir inventario, imágenes y salida nueva o vacía:
    .venv/bin/python scripts/pipelines/detection/prepare_dataset.py \
      --metadata data/annotations/detection/metadata.jsonl \
      --images data/raw --output data/processed/yolo_v2

Genera images/, labels/ y data.yaml. No filtra por revisión: comprobar el inventario.
Reparto en config/dataset.py: T01/T03/T04 train, T05 val, T02 test; excluye T06.
Las imágenes sin cajas producen TXT vacíos. Ver opciones con --help.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.prepare_detection import prepare_detection


def main() -> None:
    """Procesa los argumentos de línea de comandos y prepara el dataset YOLO."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "data" / "annotations" / "detection" / "metadata.jsonl",
        help="Inventario JSONL (data/annotations/detection/metadata.jsonl).",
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
        prepare_detection(args.metadata, args.images, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset: {exc}\n")


if __name__ == "__main__":
    main()
