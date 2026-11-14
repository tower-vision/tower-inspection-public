"""
Sube una carpeta a un dataset de Hugging Face.

- Conserva la estructura de subcarpetas.
- Agrega archivos nuevos.
- Actualiza archivos existentes con la misma ruta.
- No elimina archivos ni carpetas remotas.
- Crea el dataset privado si no existe.

Autenticación: HF_TOKEN o `hf auth login`.

Ejecutar desde la raíz del proyecto.

Ejemplo:
    .venv/bin/python scripts/upload/upload_dataset.py \
        --folder data/annotations/segmentation \
        --repo-id tower-vision/tower-data \
        --path-in-repo annotations/segmentation
"""

import argparse
import os
from pathlib import Path
from urllib.parse import quote

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError


def upload_dataset(
    folder: Path,
    repo_id: str,
    path_in_repo: str = "",
) -> str:
    """Sube una carpeta a un dataset sin borrar contenido remoto."""

    folder = folder.expanduser().resolve()

    if not folder.is_dir():
        raise ValueError(f"La carpeta no existe: {folder}")

    if not any(path.is_file() for path in folder.rglob("*")):
        raise ValueError(f"La carpeta está vacía: {folder}")

    path_in_repo = path_in_repo.strip("/")

    if any(part in (".", "..") for part in path_in_repo.split("/")):
        raise ValueError("La ruta remota no puede contener '.' o '..'.")

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)

    # Crea el dataset privado únicamente si no existe.
    # Si existe, conserva el repositorio y su contenido.
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )

    # Agrega o actualiza archivos sin eliminar otros.
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo=path_in_repo or None,
        delete_patterns=None,
        commit_message=f"Upload {path_in_repo or folder.name}",
    )

    url = f"https://huggingface.co/datasets/{repo_id}/tree/main"

    if path_in_repo:
        url += f"/{quote(path_in_repo, safe='/')}"

    return url


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--folder",
        type=Path,
        required=True,
        help="Carpeta local cuyo contenido se subirá al dataset.",
    )

    parser.add_argument(
        "--repo-id",
        default="tower-vision/tower-data",
        help="Repositorio de destino en Hugging Face.",
    )

    parser.add_argument(
        "--path-in-repo",
        default="",
        help="Ruta de destino dentro del dataset. Por defecto, la raíz.",
    )

    args = parser.parse_args()

    try:
        url = upload_dataset(
            folder=args.folder,
            repo_id=args.repo_id,
            path_in_repo=args.path_in_repo,
        )
    except (OSError, ValueError, HfHubHTTPError) as exc:
        parser.exit(1, f"No se pudo subir la carpeta: {exc}\n")

    print(f"Carpeta subida correctamente: {url}")


if __name__ == "__main__":
    main()
