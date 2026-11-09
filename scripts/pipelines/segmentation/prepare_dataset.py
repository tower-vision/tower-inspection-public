"""Prepara el dataset YOLO de estructura desde fotos y máscaras SAM.

Ejecutar desde la raíz:
    .venv/bin/python scripts/pipelines/segmentation/prepare_dataset.py

Por defecto enlaza las fotos originales con rutas relativas para ahorrar disco.
Usar --image-mode copy para obtener una copia independiente de las imágenes.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.prepare_segmentation import prepare_segmentation


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--masks", type=Path,
                        default=ROOT / "data/annotations/segmentation/masks")
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/yolo_seg")
    parser.add_argument("--image-mode", choices=("symlink", "copy"), default="symlink")
    args = parser.parse_args()
    try:
        prepare_segmentation(args.masks, args.images, args.output, args.image_mode)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset de segmentación: {exc}\n")


if __name__ == "__main__":
    main()
