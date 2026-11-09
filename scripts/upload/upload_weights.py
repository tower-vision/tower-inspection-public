r"""Sube una carpeta a tower-vision/tower-weights. Usa HF_TOKEN o hf auth login.
Ejecutar desde la raíz del proyecto.

Subir todos los resultados de segmentación:
    .venv/bin/python scripts/upload/upload_weights.py --folder artifacts/segmentation

Subir solo los pesos de un experimento a una subcarpeta remota:
    .venv/bin/python scripts/upload/upload_weights.py \
      --folder artifacts/segmentation/yolo26l_seg_1024_seed42/weights \
      --repo-id tower-vision/tower-weights \
      --path-in-repo segmentation/yolo26l_seg_1024_seed42/weights

Sube todo el contenido conservando subcarpetas. Crea el repo privado si falta;
actualiza archivos coincidentes. Ver opciones con --help.
"""

import argparse
from pathlib import Path
import sys

from huggingface_hub.errors import HfHubHTTPError

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.huggingface import upload_weights


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--folder", type=Path, required=True,
                        help="Carpeta local cuyo contenido se subirá al repositorio.")
    parser.add_argument("--repo-id", default="tower-vision/tower-weights")
    parser.add_argument("--path-in-repo", default="",
                        help="Carpeta de destino dentro del repo; por defecto, la raíz.")
    args = parser.parse_args()

    try:
        url = upload_weights(args.folder, args.repo_id, args.path_in_repo)
    except (OSError, ValueError, HfHubHTTPError) as exc:
        parser.exit(1, f"No se pudo subir la carpeta: {exc}\n")
    print(f"Carpeta subida: {url}")


if __name__ == "__main__":
    main()
