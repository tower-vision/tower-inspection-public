"""
Descarga un submuestreo de una carpeta de tower-vision/tower-data.

A diferencia de ``download_dataset.py`` (que baja carpetas completas), este
script lista los archivos de una subcarpeta, toma uno de cada ``--step`` y
descarga solo esos. Pensado para reconstruccion: muchas fotos consecutivas del
dron son casi identicas, y para SfM alcanza con un subconjunto bien distribuido.

Usa las credenciales guardadas por ``hf auth login`` o ``HF_TOKEN`` si el
dataset es privado.

Ejemplo:
    # 1 de cada 5 panoramicas de T02 (~83 imagenes de 417) en data/raw
    python scripts/download/download_subset.py --folder T02/panoramic --step 5

    # 1 de cada 10, a otro destino
    python scripts/download/download_subset.py --folder T02/panoramic --step 10 --output-dir data/raw
"""

import argparse

from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "tower-vision/tower-data"


def download_subset(folder: str, step: int, output_dir: str) -> list[str]:
    """Descarga uno de cada ``step`` archivos de ``folder`` dentro del dataset.

    Args:
        folder: Prefijo de la carpeta en el repo, por ejemplo ``T02/panoramic``.
        step: Paso del submuestreo. ``step=5`` toma uno de cada cinco archivos
            (en orden de nombre); ``step=1`` descarga todos.
        output_dir: Carpeta local de destino; se conserva la estructura del repo.

    Returns:
        La lista de rutas del repo efectivamente descargadas, en orden.

    El orden es alfabetico por nombre de archivo. Para capturas de dron con
    nombres secuenciales (``DJI_..._0146``, ``0147``, ...) eso equivale al orden
    temporal, de modo que el submuestreo queda distribuido a lo largo del barrido.
    """
    prefix = folder.strip("/") + "/"
    files = sorted(f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.startswith(prefix))
    if not files:
        raise ValueError(f"No se encontraron archivos bajo {prefix!r} en {REPO_ID}")

    chosen = files[::step]
    print(f"{len(files)} archivos en {prefix} -> se descargaran {len(chosen)} (1 de cada {step})")

    for i, f in enumerate(chosen, start=1):
        hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=output_dir)
        print(f"  [{i}/{len(chosen)}] {f}")

    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, help="Carpeta en el repo, p.ej. T02/panoramic")
    parser.add_argument("--step", type=int, default=5, help="Tomar 1 de cada N archivos (default 5)")
    parser.add_argument("--output-dir", default="data/raw", help="Carpeta de destino")
    args = parser.parse_args()

    if args.step < 1:
        parser.error("--step debe ser un entero mayor o igual a 1")

    download_subset(folder=args.folder, step=args.step, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
