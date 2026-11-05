"""
Descarga las imágenes de `detection` (conjunto publicado en Hugging Face)
correspondientes a un lote de artifacts/panoramic/panoramic_batches.json.

Cada asignación del lote es una panorámica "TXX/panoramic/NOMBRE"; su gemelo en
el dataset es "TXX/detection/NOMBRE". Se descargan sólo los gemelos que existen
en el repositorio, es decir, las panorámicas de ese lote que fueron seleccionadas para detección.
Conserva la estructura del dataset y omite los archivos ya existentes.

Ejemplos:
    # Las imágenes de detection del lote 1 (p. ej. las de un compañero)
    python scripts/download/download_detection_batch.py --lote lote_1

    # Sólo ver cuántas son, sin descargar
    python scripts/download/download_detection_batch.py --lote lote_1 --dry-run
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from tqdm import tqdm

REPO_ID = "tower-vision/tower-data"
BATCHES = Path("artifacts/panoramic/panoramic_batches.json")


def detection_twin(panoramic_path: str) -> str:
    """TXX/panoramic/NOMBRE -> TXX/detection/NOMBRE."""
    torre, _, nombre = panoramic_path.split("/")
    return f"{torre}/detection/{nombre}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lote", required=True, help="Id del lote, p. ej. lote_1")
    parser.add_argument("--output-dir", default="data/raw", help="Carpeta de destino")
    parser.add_argument("--batches", default=str(BATCHES), help="JSON de lotes")
    parser.add_argument("--dry-run", action="store_true",
                        help="Sólo informar cuántas se descargarían")
    args = parser.parse_args()

    asignaciones = json.loads(Path(args.batches).read_text(encoding="utf-8"))["asignaciones"]
    lote = [ruta for ruta, l in asignaciones.items() if l == args.lote]
    if not lote:
        lotes = sorted(set(asignaciones.values()))
        raise SystemExit(f"Lote '{args.lote}' sin imagenes. Disponibles: {lotes}")

    repo = set(list_repo_files(REPO_ID, repo_type="dataset"))
    twins = [detection_twin(r) for r in lote]
    en_detection = [t for t in twins if t in repo]

    output_dir = Path(args.output_dir)
    pending = [t for t in en_detection if not (output_dir / t).exists()]
    print(f"{args.lote}: {len(lote)} asignadas | en detection de HF: "
          f"{len(en_detection)} | ya en disco: {len(en_detection) - len(pending)} | "
          f"a descargar: {len(pending)}.")

    if args.dry_run:
        return
    for filename in tqdm(pending, desc="Descargando", unit="archivo"):
        hf_hub_download(REPO_ID, filename, repo_type="dataset", local_dir=output_dir)
    print("Listo.")


if __name__ == "__main__":
    main()
