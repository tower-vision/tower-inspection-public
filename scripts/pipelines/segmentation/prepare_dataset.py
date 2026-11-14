r"""Exporta fotos y máscaras SAM como YOLO de clase structure.
Desde la raíz, usar los contornos revisados de outline_v1/masks y data/raw/:
    .venv/bin/python scripts/pipelines/segmentation/prepare_dataset.py

Usar las máscaras obtenidas con download_dataset.py --segmentation:
    .venv/bin/python scripts/pipelines/segmentation/prepare_dataset.py \
      --masks data/raw/annotations/segmentation/masks --images data/raw \
      --output data/processed/yolo_seg_descargado

Copiar fotos en vez de crear enlaces relativos:
    .venv/bin/python scripts/pipelines/segmentation/prepare_dataset.py \
      --image-mode copy --output data/processed/yolo_seg_copy

La salida debe ser nueva o vacía; por defecto, data/processed/yolo_seg_outline/.
Genera images/, labels/ y data.yaml con el reparto de config/dataset.py.
Los enlaces necesitan las fotos originales. Ver opciones con --help.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.prepare_segmentation import prepare_segmentation


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--masks",
        type=Path,
        default=ROOT / "data/annotations/segmentation/outline_v1/masks",
    )
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/processed/yolo_seg_outline"
    )
    parser.add_argument("--image-mode", choices=("symlink", "copy"), default="symlink")
    args = parser.parse_args()
    try:
        prepare_segmentation(args.masks, args.images, args.output, args.image_mode)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset de segmentación: {exc}\n")


if __name__ == "__main__":
    main()
