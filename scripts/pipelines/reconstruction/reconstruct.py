"""Ejecuta SfM con un YAML; las rutas se resuelven desde el directorio actual."""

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
