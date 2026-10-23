"""
Descarga una carpeta pública de Drive en data/raw/T01/{zoom,panoramic}/.

Para ejecutarlo:
    python scripts/download_drive.py "URL_DE_LA_CARPETA_RAIZ"
"""

import argparse
import re
from pathlib import Path
import gdown

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def initialize_data_directories(project_root: Path) -> None:
    for directory in (
        "manifests",
        "annotations/imports",
        "annotations/master",
        "splits",
    ):
        (project_root / "data" / directory).mkdir(parents=True, exist_ok=True)
    for number in range(1, 7):
        for camera_type in ("zoom", "panoramic"):
            (project_root / "data/raw" / f"T{number:02d}" / camera_type).mkdir(
                parents=True, exist_ok=True
            )


def download_drive(url: str, project_root: Path = PROJECT_ROOT) -> list[str]:
    """Valida la estructura <T y dos dígitos>/<tipo>/ y descarga sus archivos."""

    initialize_data_directories(project_root)
    destination = project_root / "data/raw"
    entries = gdown.download_folder(
        url=url, output=str(destination), skip_download=True, use_cookies=False
    )
    if entries is None:
        raise RuntimeError(
            "No se pudo listar la carpeta. Revisá el enlace y los permisos."
        )

    # Validar todo antes de descargar; conservar subcarpetas dentro de cada tipo.
    for entry in entries:
        path = Path(entry.path)
        if ".." in path.parts or not re.fullmatch(
            r"T[0-9]{2}/(zoom|panoramic)/.+", path.as_posix()
        ):
            raise ValueError(
                f"Ruta inválida: {entry.path}. Se espera T01/zoom/archivo."
            )

    files = []
    for entry in entries:
        output = destination / entry.path
        output.parent.mkdir(parents=True, exist_ok=True)
        downloaded = gdown.download(
            id=entry.id, output=str(output), resume=True, use_cookies=False
        )
        if downloaded is None:
            raise RuntimeError(f"No se pudo descargar: {entry.path}")
        files.append(downloaded)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "url", help="Enlace de la carpeta raíz que contiene las torres."
    )
    args = parser.parse_args()
    try:
        files = download_drive(args.url)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(f"\nDescarga terminada. Archivos procesados: {len(files)}")


if __name__ == "__main__":
    main()
