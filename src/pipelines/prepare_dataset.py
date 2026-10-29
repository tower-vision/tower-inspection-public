r"""Prepara un dataset YOLO a partir de las imágenes y anotaciones revisadas.

Desde la raíz del repositorio, con las dependencias instaladas y las imágenes
descargadas, ejecutar:

    .venv/bin/python -m src.pipelines.prepare_dataset

Por defecto lee el inventario artifacts/metadata.jsonl, busca las imágenes en
data/raw/ y escribe el resultado en data/processed/yolo/. Para usar otras rutas:

    .venv/bin/python -m src.pipelines.prepare_dataset \
        --metadata artifacts/metadata.jsonl --images data/raw \
        --output data/processed/yolo_v2

--metadata indica el archivo JSONL con las anotaciones; --images, la carpeta
raíz de las imágenes; y --output, la carpeta de salida, que debe ser nueva o
estar vacía. Las rutas relativas se resuelven desde el directorio de ejecución.

El script valida todo el inventario y exporta solo registros con estado reviewed,
incluidas las negativas confirmadas. Distribuye las imágenes por torre: T01,
T03 y T04 para train; T05 para val; T02 para test. T06 queda fuera. El reparto
puede modificarse en config/dataset.py (SPLIT_TOWERS).

La salida contiene las imágenes en images/, las etiquetas YOLO en labels/ y la
configuración data.yaml. Cada imagen tiene una etiqueta .txt con sus cajas; si
es una negativa confirmada, el archivo está vacío. La ruta de data.yaml se
imprime al terminar. Para consultar los argumentos, ejecutar con --help.
"""

import argparse
from pathlib import Path

from config.dataset import SPLIT_TOWERS
from src.preprocessing import export_yolo

ROOT = Path(__file__).resolve().parents[2]


def prepare_dataset(
    metadata_path: Path = ROOT / "artifacts" / "metadata.jsonl",
    images_dir: Path = ROOT / "data" / "raw",
    output_dir: Path = ROOT / "data" / "processed" / "yolo",
) -> Path:
    """Exporta las imágenes revisadas y sus anotaciones al formato YOLO.

    Distribuye las imágenes en train, val y test según las torres definidas
    en ``config/dataset.py``. La carpeta de salida debe ser nueva o estar vacía.

    Args:
        metadata_path (Path, optional): Inventario de imágenes y anotaciones en
            formato JSONL. Por defecto, ``artifacts/metadata.jsonl``.
        images_dir (Path, optional): Carpeta raíz de las imágenes originales.
            Por defecto, ``data/raw``.
        output_dir (Path, optional): Carpeta donde se crea el dataset YOLO.
            Por defecto, ``data/processed/yolo``.

    Raises:
        FileExistsError: Si la salida existe y no es una carpeta vacía.
        ValueError: Si los metadatos o la distribución de torres son inválidos.
        OSError: Si ocurre un error al leer o escribir archivos.

    Returns:
        Path: Ruta absoluta al archivo de configuración ``data.yaml`` generado.
    """
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(
            f"La salida debe ser una carpeta nueva o vacía: {output_dir}"
        )

    return export_yolo(
        metadata_path=str(metadata_path),
        images_dir=str(images_dir),
        split_towers=SPLIT_TOWERS,
        output_dir=str(output_dir),
    )


def main() -> None:
    """Procesa los argumentos de línea de comandos y prepara el dataset YOLO."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "artifacts" / "metadata.jsonl",
        help="Inventario JSONL (por defecto: artifacts/metadata.jsonl).",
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
        yaml_path = prepare_dataset(args.metadata, args.images, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset: {exc}\n")

    print(f"Dataset preparado. Configuración YOLO: {yaml_path}")


if __name__ == "__main__":
    main()
