"""
Descarga sólo las panorámicas asignadas a un lote según
artifacts/panoramic_batches.json (campo "asignaciones": ruta -> lote_X).

Conserva la estructura del dataset y omite los archivos ya existentes.

Ejemplos:
    # Descargar las imagenes del lote 2
    python scripts/download_lote.py --lote lote_2

    # Elegir destino
    python scripts/download_lote.py --lote lote_2 --output-dir data/raw
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from tqdm import tqdm

REPO_ID = "tower-vision/tower-data"
BATCHES = Path("artifacts/panoramic_batches.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lote", required=True, help="Id del lote, p.ej. lote_2")
    parser.add_argument("--output-dir", default="data/raw", help="Carpeta de destino")
    parser.add_argument("--batches", default=str(BATCHES), help="JSON de lotes")
    parser.add_argument("--incluir-en-zoom", action="store_true",
                        help="No saltear las que ya tienen archivo en zoom")
    parser.add_argument("--incluir-retiradas", action="store_true",
                        help="No saltear las que fueron retiradas a recuperacion")
    args = parser.parse_args()

    data = json.loads(Path(args.batches).read_text(encoding="utf-8"))
    asignaciones = data["asignaciones"]
    files = [ruta for ruta, lote in asignaciones.items() if lote == args.lote]
    if not files:
        lotes = sorted({l for l in asignaciones.values()})
        raise SystemExit(f"Lote '{args.lote}' sin imagenes. Disponibles: {lotes}")

    output_dir = Path(args.output_dir)
    archive = output_dir / ".panoramic_review_removed"

    def zoom_twin(ruta):
        # ruta = "TXX/panoramic/NOMBRE" -> "TXX/zoom/NOMBRE"
        torre, _, nombre = ruta.split("/")
        return output_dir / torre / "zoom" / nombre

    pending, skip_present, skip_zoom, skip_removed = [], 0, 0, 0
    for ruta in files:
        if (output_dir / ruta).exists():
            skip_present += 1                      # ya esta en panoramic
        elif not args.incluir_en_zoom and zoom_twin(ruta).exists():
            skip_zoom += 1                         # ya tiene copia en zoom
        elif not args.incluir_retiradas and (archive / ruta).exists():
            skip_removed += 1                      # fue retirada a recuperacion
        else:
            pending.append(ruta)

    print(f"{args.lote}: {len(files)} asignadas | ya en panoramic: {skip_present} | "
          f"ya en zoom: {skip_zoom} | retiradas: {skip_removed} | a descargar: {len(pending)}.")
    for filename in tqdm(pending, desc="Descargando", unit="archivo"):
        hf_hub_download(REPO_ID, filename, repo_type="dataset", local_dir=output_dir)

    print("Listo.")


if __name__ == "__main__":
    main()
