"""
Descarga el dataset usando src/data/huggingface.py.

Descargar todo:
.venv/bin/python scripts/download/download_dataset.py
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.huggingface import download_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="tower-vision/tower-data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--revision", help="Rama, etiqueta o commit del dataset")
    parser.add_argument("--include", nargs="+", help="Patrones de archivos a descargar")
    args = parser.parse_args()

    path = download_dataset(
        repo_id=args.repo_id,
        output_dir=args.output_dir,
        revision=args.revision,
        include=args.include,
    )
    print(f"Dataset descargado en: {path}")


if __name__ == "__main__":
    main()
