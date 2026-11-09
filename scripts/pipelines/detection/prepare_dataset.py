r"""Prepara un dataset YOLO a partir de las imágenes y anotaciones.

Desde la raíz del repositorio, con las dependencias instaladas y las imágenes
descargadas, ejecutar:

    .venv/bin/python -m src.pipelines.prepare_detection

Por defecto lee data/annotations/detection/metadata.jsonl, busca las imágenes en
data/raw/ y escribe el resultado en data/processed/yolo/. Para usar otras rutas:

    .venv/bin/python -m src.pipelines.prepare_detection \
        --metadata data/annotations/detection/metadata.jsonl --images data/raw \
        --output data/processed/yolo_v2

--metadata indica el archivo JSONL con las anotaciones; --images, la carpeta
raíz de las imágenes; y --output, la carpeta de salida, que debe ser nueva o
estar vacía. Las rutas relativas se resuelven desde el directorio de ejecución.

El script valida todo el inventario y exporta los registros de las torres
incluidas sin filtrar por estado de revisión. Distribuye las imágenes por torre: T01,
T03 y T04 para train; T05 para val; T02 para test. T06 queda fuera. El reparto
puede modificarse en config/dataset.py (SPLIT_TOWERS).

La salida contiene las imágenes en images/, las etiquetas YOLO en labels/ y la
configuración data.yaml. Cada imagen tiene una etiqueta .txt con sus cajas; si
no tiene cajas, el archivo está vacío. Para consultar los argumentos,
ejecutar con --help.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.prepare_detection import prepare_detection


def main() -> None:
    """Procesa los argumentos de línea de comandos y prepara el dataset YOLO."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "data" / "annotations" / "detection" / "metadata.jsonl",
        help="Inventario JSONL (data/annotations/detection/metadata.jsonl).",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=ROOT / "data" / "raw",
        help="Raíz de imágenes (por defecto: data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "yolo",
        help="Carpeta de salida nueva o vacía (por defecto: data/processed/yolo).",
    )
    args = parser.parse_args()

    try:
        prepare_detection(args.metadata, args.images, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset: {exc}\n")


if __name__ == "__main__":
    main()
