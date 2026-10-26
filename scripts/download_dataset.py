"""
Descarga tower-vision/tower-data (usa HF_TOKEN si el dataset es privado).

Ejemplo:
    # Descargar todo en data/raw
    python scripts/download_dataset.py

    # Elegir destino y descargar solo zoom
    python scripts/download_dataset.py --output-dir data/raw --include "*/zoom/*"
"""

import argparse

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/raw", help="Carpeta de destino")
    parser.add_argument("--include", nargs="+", help="Patrones de archivos a descargar")
    args = parser.parse_args()

    snapshot_download(
        repo_id="tower-vision/tower-data",
        repo_type="dataset",
        local_dir=args.output_dir,
        allow_patterns=args.include,
    )


if __name__ == "__main__":
    main()
