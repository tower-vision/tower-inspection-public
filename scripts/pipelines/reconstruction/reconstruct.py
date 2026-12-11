r"""Reconstruye fotos originales con SfM en CPU; con gps.yaml queda en metros.
Desde la raíz, usar el YAML de T02:
    .venv/bin/python -m scripts.pipelines.reconstruction.reconstruct \
      --config config/reconstruction/base.yaml

Con emparejamiento por GPS y escala en metros:
    .venv/bin/python -m scripts.pipelines.reconstruction.reconstruct \
      --config config/reconstruction/gps.yaml

Limitar fotos únicas y cambiar la salida:
    .venv/bin/python -m scripts.pipelines.reconstruction.reconstruct \
      --max-images 30 --output artifacts/reconstruction/T02_prueba

El YAML define image_dirs, matcher, resolución SIFT e hilos. Las rutas parten
del directorio actual; la salida debe ser nueva o vacía y estar fuera de las entradas.
Genera inventario, base COLMAP, submodelos, points.ply, cameras.json y summary.json.
Deduplica por SHA-256 y excluye derivados. Ver opciones con --help.
"""

import argparse
import logging
from pathlib import Path

from src.pipelines.reconstruct import reconstruct
from src.utils.config import load_config


def main() -> None:
    """Lee la configuración y permite acotar una corrida desde la consola."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("config/reconstruction/base.yaml")
    )
    parser.add_argument(
        "--max-images", type=int, help="Límite determinista de fotos únicas."
    )
    parser.add_argument("--output", type=Path, help="Carpeta de salida nueva o vacía.")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_images is not None:
        config["max_images"] = args.max_images
    if args.output is not None:
        config["output_dir"] = args.output
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    summary_path = reconstruct(**config)
    print(f"Resumen de la reconstrucción: {summary_path}")


if __name__ == "__main__":
    main()
