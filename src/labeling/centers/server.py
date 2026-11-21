"""Visor local para marcar a mano los centros de coating_loss.

Uso, desde la raíz del repositorio:
    .venv/bin/python src/labeling/centers/server.py

Reutiliza el almacén del visor de cajas (bloqueo, respaldos, versiones y reparto de
reviewers), pero edita objects.center del manifiesto de centros. Las cajas del
inventario de detección se muestran solo como guía de dónde está el daño.
"""
import argparse
import importlib.util
import json
import math
import sys
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from PIL import Image

_boxes_spec = importlib.util.spec_from_file_location(
    "boxes_server", Path(__file__).resolve().parents[1] / "boxes" / "server.py"
)
boxes = importlib.util.module_from_spec(_boxes_spec)
_boxes_spec.loader.exec_module(boxes)
# Esta copia del módulo es solo del visor de centros: "rechecked" marca el repaso de una
# imagen ya revisada y se guarda junto al estado de revisión, no en las etiquetas.
boxes.REVIEW_FIELDS = (*boxes.REVIEW_FIELDS, "rechecked")

ROOT = boxes.ROOT
REVIEWERS = boxes.REVIEWERS
DEFAULT_METADATA = ROOT / "data/annotations/center_detection/metadata_center.jsonl"
DEFAULT_GUIDES = ROOT / "data/annotations/detection/metadata.jsonl"
DEFAULT_STATE = ROOT / "artifacts/centers"
DEFAULT_WEIGHTS = ROOT / "artifacts/center_detection/resnet18_layer4_1024_reviewed_20261120/last.pt"

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))


class CenterStore(boxes.Store):
    """Almacén del visor de cajas adaptado a puntos [x, y]."""

    def __init__(self, metadata, images, batches=None, state_dir=None, guides=None):
        super().__init__(metadata, images, batches, state_dir or DEFAULT_STATE)
        self.guides = {}
        if guides and Path(guides).exists():
            for line in Path(guides).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.guides[row["file_name"]] = row.get("objects", {}).get("bbox", [])

    def entry(self, record):
        """Agrega las cajas de detección de la misma foto como guía de solo lectura."""
        return {**super().entry(record), "guide_boxes": self.guides.get(record["file_name"], [])}

    def save(self, payload):
        """Valida y guarda los centros, el estado y la nota de una imagen.

        Los puntos son [x, y] en píxeles de la foto original. Al marcar la imagen
        como revisada, center_source pasa a "manual".
        """
        with boxes.file_lock(self.lock_path):
            self.recover_transaction()
            rows = self.read_records()
            index = payload["index"]
            if type(index) is not int or not 0 <= index < len(rows):
                raise ValueError("Imagen inválida.")
            original = rows[index]
            if payload.get("version") != boxes.version(original):
                raise boxes.ConflictError("Otra sesión modificó esta imagen. Recargá antes de continuar.")
            reviewer = payload.get("reviewer", "")
            if reviewer not in REVIEWERS:
                raise ValueError("Seleccioná Cata, Patru o Mathi como reviewer.")
            if reviewer != self.assigned_reviewer(original):
                raise ValueError("Esta imagen pertenece al lote de " + self.assigned_reviewer(original) + ".")
            status = payload.get("status")
            if status not in boxes.STATUSES:
                raise ValueError("Estado inválido.")
            note = payload.get("note", "")
            if not isinstance(note, str) or (status == "needs_review" and not note.strip()):
                raise ValueError("Agregá una nota para indicar qué falta revisar.")
            rechecked = payload.get("rechecked", False)
            if type(rechecked) is not bool:
                raise ValueError("La marca de repaso debe ser verdadera o falsa.")
            centers = payload.get("objects", {}).get("center")
            if not isinstance(centers, list):
                raise ValueError("Los centros deben ser una lista.")
            with Image.open(self.image_path(original)) as image:
                width, height = image.size
            if (original["width"], original["height"]) != (width, height):
                raise ValueError("Las dimensiones del manifiesto no coinciden con la imagen original.")
            seen = set()
            for point in centers:
                if (not isinstance(point, list) or len(point) != 2
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
                    raise ValueError("Centro inválido.")
                x, y = point
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError("Hay un centro fuera de la imagen.")
                if tuple(point) in seen:
                    raise ValueError("Hay centros duplicados.")
                seen.add(tuple(point))

            updated = deepcopy(original)
            updated["objects"] = {**original["objects"], "center": centers}
            updated.update(status=status, reviewer=reviewer)
            if status == "reviewed":
                updated["center_source"] = "manual"
            if rechecked:
                updated["rechecked"] = True
            else:
                updated.pop("rechecked", None)
            if note.strip():
                updated["note"] = note.strip()
            else:
                updated.pop("note", None)
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            backup = self.backup_dir / f"{self.metadata.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.jsonl"
            boxes.atomic_write(backup, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))
            rows[index] = updated
            labels, review = boxes.serialize_rows(rows)
            boxes.atomic_write(self.transaction_path, json.dumps({
                "metadata_path": str(self.metadata), "labels": labels, "review": review,
            }, ensure_ascii=False, allow_nan=False))
            self.recover_transaction()
            return self.entry(updated)


def make_handler(store, weights=DEFAULT_WEIGHTS):
    """Sirve el HTML de centros y calcula los mapas de calor a demanda."""
    base = boxes.make_handler(store)
    heatmap_lock = Lock()
    renderer = None

    @lru_cache(maxsize=64)
    def heatmap(image_path):
        nonlocal renderer
        if renderer is None:
            from src.labeling.centers.heatmaps import HeatmapRenderer

            renderer = HeatmapRenderer(weights)
        return renderer.render(image_path)

    class Handler(base):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self.respond(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/heatmap":
                self.serve_heatmap(url.query)
            else:
                super().do_GET()

        def serve_heatmap(self, query):
            try:
                index = int(parse_qs(query)["index"][0])
                rows = store.read()
                if not 0 <= index < len(rows):
                    raise ValueError("Imagen inválida.")
                image_path = store.image_path(rows[index])
            except (ValueError, KeyError, OSError) as error:
                self.respond(400, {"error": str(error)})
                return

            if not weights.is_file():
                self.respond(503, {"error": "Faltan los pesos del modelo. Indicá el checkpoint con --weights."})
                return
            try:
                with heatmap_lock:
                    png = heatmap(image_path)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                self.log_error("Error al generar el mapa de calor: %s", error)
                self.respond(503, {"error": "No se pudo generar el mapa de calor. Revisá la salida del servidor."})
                return
            try:
                self.respond(200, png, "image/png")
            except (BrokenPipeError, ConnectionResetError):
                pass  # El navegador cambió de foto mientras se calculaba el mapa.

    return Handler


def main():
    """Procesa la línea de comandos e inicia el visor local de centros."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--guides", type=Path, default=DEFAULT_GUIDES, help="Inventario con las cajas que se muestran como guía")
    parser.add_argument("--batches", type=Path, help="Archivo de asignaciones de reviewers")
    parser.add_argument("--state-dir", type=Path, help="Carpeta de estado (por defecto: artifacts/centers)")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Checkpoint de center-voting para los mapas de calor")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    store = CenterStore(args.metadata, args.images, args.batches, args.state_dir, args.guides)
    print(f"{len(store.read())} imágenes. Abrí http://127.0.0.1:{args.port} (Ctrl+C para cerrar)", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, args.weights))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
