r"""Descarga los .pt y .pth de tower-vision/tower-weights en weights/, con sus subcarpetas.
Usa HF_TOKEN o hf auth login. Ejecutar desde la raíz del proyecto.

Todos los pesos de YOLO y RF-DETR:
    .venv/bin/python scripts/download/download_weights.py

Solo los mejores checkpoints o una familia de experimentos:
    .venv/bin/python scripts/download/download_weights.py --include "*/best.pt"
    .venv/bin/python scripts/download/download_weights.py \
      --include "segmentation/yolo26x*/*.pt"

Elegir repositorio, revisión y destino:
    .venv/bin/python scripts/download/download_weights.py \
      --repo-id tower-vision/tower-weights --revision main \
      --output-dir weights/seleccion --include "*/best.pt" "*/last.pt"

Los patrones se aplican a rutas remotas y deben ir entre comillas.
Un patrón terminado en /best.pt también incluye checkpoint_best_total.pth de
RF-DETR con el mismo prefijo. Los archivos conservan sus nombres originales.
Solo descarga los faltantes o distintos; omite los locales con tamaño y hash correctos.
Falla si no hay coincidencias; no borra pesos previos. Ver opciones con --help.
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.huggingface import download_weights


def main() -> None:
    """
    Procesa la línea de comandos y descarga los pesos seleccionados.

    Returns:
        None: Imprime el destino o termina con código 1 si falla la descarga.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--repo-id",
        default="tower-vision/tower-weights",
        help="Repositorio de modelos (por defecto: tower-vision/tower-weights).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "weights",
        help="Raíz local de los pesos (por defecto: weights dentro del proyecto).",
    )
    parser.add_argument(
        "--revision", help="Rama, etiqueta o commit; por defecto, la revisión del repo."
    )
    parser.add_argument(
        "--include",
        nargs="+",
        metavar="PATRON",
        help="Patrones entre comillas; */best.pt incluye el mejor RF-DETR. Por defecto, todos los .pt y .pth.",
    )
    args = parser.parse_args()

    try:
        path = download_weights(
            repo_id=args.repo_id,
            output_dir=args.output_dir,
            revision=args.revision,
            include=args.include,
        )
    except (OSError, ValueError, HfHubHTTPError) as exc:
        parser.exit(1, f"No se pudieron descargar los pesos: {exc}\n")
    print(f"Pesos descargados en: {path}")


if __name__ == "__main__":
    main()
