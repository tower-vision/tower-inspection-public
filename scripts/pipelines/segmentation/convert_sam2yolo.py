r"""Convierte máscaras SAM por torre a polígonos YOLO de clase 0: structure.
Desde la raíz, convertir las máscaras locales:
    .venv/bin/python scripts/pipelines/segmentation/convert_sam2yolo.py \
      --source-dir data/annotations/segmentation/masks \
      --output-dir data/annotations/segmentation/labels

Para máscaras descargadas, usar --source-dir data/raw/annotations/segmentation/masks.
Ambas opciones son obligatorias; la salida debe ser nueva o vacía.
Escribe TXT por torre, sin copiar fotos ni crear splits. Los polígonos no
conservan huecos interiores. Ver opciones con --help.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.segmentation.convert_sam2yolo import convert


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SAM masks to YOLO labels.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing one mask folder per tower.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where YOLO labels will be saved.",
    )
    args = parser.parse_args()
    if not args.source_dir.is_dir():
        parser.error(f"Source directory does not exist: {args.source_dir}")
    try:
        convert(args.source_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudieron convertir las máscaras: {exc}\n")


if __name__ == "__main__":
    main()
