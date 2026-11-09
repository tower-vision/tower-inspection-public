r"""Sube una carpeta de pesos o resultados a Hugging Face.

Desde la raíz del proyecto:
    .venv/bin/python scripts/upload/upload_weights.py \
        --folder artifacts/segmentation --repo-id tower-vision/tower-segmentation

Usa HF_TOKEN o `hf auth login`. Sube el contenido de la carpeta y conserva sus
subcarpetas. Si el repositorio no existe, lo crea privado.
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
    parser.add_argument("--repo-id", default="tower-vision/tower-segmentation")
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
