"""
Descarga tower-vision/tower-data (usa HF_TOKEN si el dataset es privado).
Conserva la estructura del dataset y omite los archivos que ya existen en el
destino, incluso si cambiaron en el repositorio.

Ejemplo:
    # Descargar todo en data/raw
    python scripts/download/download_dataset.py

    # Elegir destino y descargar solo detection
    python scripts/download/download_dataset.py --output-dir data/raw --include "*/detection/*"

    # Descargar solo panoramic
    python scripts/download/download_dataset.py --include "*/panoramic/*"
"""

import argparse
from fnmatch import fnmatch
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from tqdm import tqdm

REPO_ID = "tower-vision/tower-data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/raw", help="Carpeta de destino")
    parser.add_argument("--include", nargs="+", help="Patrones de archivos a descargar")
    args = parser.parse_args()

    files = list_repo_files(REPO_ID, repo_type="dataset")
    if args.include:
        files = [f for f in files if any(fnmatch(f, pattern) for pattern in args.include)]

    output_dir = Path(args.output_dir)
    missing = [f for f in files if not (output_dir / f).exists()]
    print(f"{len(files) - len(missing)} archivos existentes; se descargarán {len(missing)}.")
    for filename in tqdm(missing, desc="Descargando archivos", unit="archivo"):
        hf_hub_download(REPO_ID, filename, repo_type="dataset", local_dir=output_dir)


if __name__ == "__main__":
    main()
