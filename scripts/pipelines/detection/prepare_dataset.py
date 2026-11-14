"""Genera recortes SAHI y etiquetas YOLO usando config/crops/config.yaml."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.cropping.cropper import DEFAULT_CONFIG
from src.pipelines.prepare_crops import prepare_crops_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        print(prepare_crops_from_config(args.config))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset: {exc}\n")


if __name__ == "__main__":
    main()
