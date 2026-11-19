r"""Descarga tower-vision/tower-data en data/raw/. Usa HF_TOKEN o hf auth login.
Ejecutar desde la raíz del proyecto con el entorno instalado.

Dataset completo:
    .venv/bin/python scripts/download/download_dataset.py

Solo detection o torres específicas:
    .venv/bin/python scripts/download/download_dataset.py --include "*/detection/*"
    .venv/bin/python scripts/download/download_dataset.py --include "T01/*" "T02/*"

Solo imágenes de detección reales en data/raw/ y sintéticas en data/synthetic/:
    .venv/bin/python scripts/download/download_dataset.py \
      --include "T*/detection/*.[jJ][pP][gG]" "T*/detection/*.[pP][nN][gG]"
    .venv/bin/python scripts/download/download_dataset.py \
      --include "synthetic/T*/*.[jJ][pP][gG]" --output-dir data

Máscaras, etiquetas revisadas, manifiesto y fotos; prefiere detection:
    .venv/bin/python scripts/download/download_dataset.py --segmentation

Otra versión y destino; --repo-id cambia el repositorio:
    .venv/bin/python scripts/download/download_dataset.py \
      --revision main --output-dir data/raw_seg --segmentation

Datasets externos del equipo en data/external/:
    .venv/bin/python scripts/download/download_dataset.py \
      --include "external/**" --output-dir data

Dataset sintético (imágenes y anotaciones) en data/synthetic/:
    .venv/bin/python scripts/download/download_dataset.py \
      --include "synthetic/**" --output-dir data

Reconstrucciones en data/raw/T02/reconstruction/ (conserva las rutas remotas):
    .venv/bin/python scripts/download/download_dataset.py --include "*/reconstruction/*"
    .venv/bin/python scripts/download/download_dataset.py --include "T02/reconstruction/*"

--include y --segmentation son excluyentes. Citar los patrones entre comillas.
Conserva las rutas remotas: las máscaras quedan en
data/raw/annotations/segmentation/masks/. Los experimentos detectan esa ruta.
--segmentation aparta versiones antiguas tras validar los hashes del bundle.
Los filtros --include conservan descargas anteriores. --revision admite un hash de commit.
Consultar todas las opciones con --help.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.huggingface import download_dataset


def main() -> None:
    """
    Procesa la línea de comandos y descarga los datos seleccionados.

    Returns:
        None: Imprime la carpeta donde se descargó el dataset.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--repo-id", default="tower-vision/tower-data",
        help="Repositorio de datasets (por defecto: tower-vision/tower-data).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/raw",
        help="Raíz local de descarga (por defecto: data/raw dentro del proyecto).",
    )
    parser.add_argument(
        "--revision", help="Rama, etiqueta o commit; por defecto, la revisión del repo."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--include", nargs="+", metavar="PATRON",
        help='Uno o más patrones de rutas remotas entre comillas, como "T01/*".',
    )
    selection.add_argument(
        "--segmentation", action="store_true",
        help="Solo máscaras y sus fotos; prefiere detection. Excluye --include.",
    )
    args = parser.parse_args()

    path = download_dataset(
        repo_id=args.repo_id,
        output_dir=args.output_dir,
        revision=args.revision,
        include=args.include,
        segmentation_only=args.segmentation,
    )
    print(f"Dataset descargado en: {path}")


if __name__ == "__main__":
    main()
