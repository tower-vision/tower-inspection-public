"""Visor local para marcar a mano los centros de coating_loss.

Uso, desde la raíz del repositorio:
    .venv/bin/python src/labeling/centers/server.py

"""

import argparse
import json
import math
import sys
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_METADATA = ROOT / "data/annotations/center_detection/metadata_center.jsonl"
DEFAULT_STATE = ROOT / "artifacts/centers"
DEFAULT_WEIGHTS = ROOT / "artifacts/center_detection/all_real_25e/last.pt"
WEIGHTS_REPO = "tower-vision/tower-weights"
WEIGHTS_FILENAME = "center_detection/all_real_25e/last.pt"

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from config.dataset import EXCLUDED_TOWERS
from src.labeling.centers import storage

REVIEWERS = storage.REVIEWERS


class CenterStore(storage.Store):
    """Almacén de puntos [x, y] y revisiones."""

    def __init__(
        self, metadata, images, batches=None, state_dir=None, *, review_round=None
    ):
        if batches is not None and review_round is not None:
            raise ValueError("Elegí un reparto general o una ronda de repaso.")
        self.round_path = Path(review_round) if review_round is not None else None
        self.round_id = None
        self.round_priorities = {}
        super().__init__(metadata, images, batches, state_dir or DEFAULT_STATE)

    def load_batches(self):
        if self.round_path is None:
            return super().load_batches()
        round_data = json.loads(self.round_path.read_text(encoding="utf-8"))
        round_id = round_data.get("round_id")
        entries = round_data.get("assignments")
        if (
            not isinstance(round_id, str)
            or not round_id.strip()
            or not isinstance(entries, list)
            or not entries
        ):
            raise ValueError(f"Ronda de repaso inválida: {self.round_path}")

        inventory = {
            (r["tower_id"], r["file_name"]): r.get("split") for r in self.read()
        }
        assignments = {}
        counts = dict.fromkeys(REVIEWERS, 0)
        for entry in entries:
            key = (entry["tower_id"], entry["file_name"])
            reviewer = entry["reviewer"]
            if key not in inventory or key in assignments or reviewer not in counts:
                raise ValueError(f"Asignación de repaso inválida: {key[1]}")
            if entry.get("split") != inventory[key]:
                raise ValueError(f"Cambió el split de una imagen de la ronda: {key[1]}")
            counts[reviewer] += 1
            assignments[key] = reviewer
            self.round_priorities[key] = counts[reviewer]
        self.round_id = round_id
        return assignments

    def assigned_reviewer(self, record):
        if record["tower_id"] in EXCLUDED_TOWERS:
            return None
        if self.round_id is None:
            return super().assigned_reviewer(record)
        return self.assignments.get((record["tower_id"], record["file_name"]))

    def entry(self, record):
        """Agrega el progreso de la ronda al registro del visor."""
        entry = super().entry(record)
        priority = self.round_priorities.get((record["tower_id"], record["file_name"]))
        if priority is not None:
            entry["round_priority"] = priority
            entry["record"] = {
                **record,
                "rechecked": self.round_id in record.get("rechecked_rounds", ()),
            }
        return entry

    def save(self, payload):
        """Valida y guarda los centros, el estado y la nota de una imagen.

        Los puntos son [x, y] en píxeles de la foto original. Al marcar la imagen
        como revisada, center_source pasa a "manual".
        """
        with storage.file_lock(self.lock_path):
            self.recover_transaction()
            rows = self.read_records()
            index = payload["index"]
            if type(index) is not int or not 0 <= index < len(rows):
                raise ValueError("Imagen inválida.")
            original = rows[index]
            if payload.get("version") != storage.version(original):
                raise storage.ConflictError(
                    "Otra sesión modificó esta imagen. Recargá antes de continuar."
                )
            reviewer = payload.get("reviewer", "")
            if reviewer not in REVIEWERS:
                raise ValueError("Seleccioná Cata, Patru o Mathi como reviewer.")
            assigned = self.assigned_reviewer(original)
            if not assigned:
                raise ValueError("Esta imagen no pertenece a la ronda de repaso.")
            if reviewer != assigned:
                raise ValueError("Esta imagen pertenece al lote de " + assigned + ".")
            status = payload.get("status")
            if status not in storage.STATUSES:
                raise ValueError("Estado inválido.")
            note = payload.get("note", "")
            if not isinstance(note, str) or (
                status == "needs_review" and not note.strip()
            ):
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
                raise ValueError(
                    "Las dimensiones del manifiesto no coinciden con la imagen original."
                )
            seen = set()
            for point in centers:
                if (
                    not isinstance(point, list)
                    or len(point) != 2
                    or any(
                        type(v) not in (int, float) or not math.isfinite(v)
                        for v in point
                    )
                ):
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
            if self.round_id is not None:
                completed = set(updated.get("rechecked_rounds", ()))
                if rechecked and status == "reviewed":
                    completed.add(self.round_id)
                else:
                    completed.discard(self.round_id)
                if completed:
                    updated["rechecked_rounds"] = sorted(completed)
                else:
                    updated.pop("rechecked_rounds", None)
            elif rechecked:
                updated["rechecked"] = True
            else:
                updated.pop("rechecked", None)
            if note.strip():
                updated["note"] = note.strip()
            else:
                updated.pop("note", None)
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            backup = (
                self.backup_dir
                / f"{self.metadata.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.jsonl"
            )
            storage.atomic_write(
                backup,
                "".join(
                    json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                    for r in rows
                ),
            )
            rows[index] = updated
            labels, review = storage.serialize_rows(rows)
            storage.atomic_write(
                self.transaction_path,
                json.dumps(
                    {
                        "metadata_path": str(self.metadata),
                        "labels": labels,
                        "review": review,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                ),
            )
            self.recover_transaction()
            return self.entry(updated)


def resolve_weights(weights: Path | None) -> Path:
    if weights is not None:
        if not weights.is_file():
            raise FileNotFoundError(f"No existe el checkpoint indicado: {weights}")
        return weights
    if DEFAULT_WEIGHTS.is_file():
        return DEFAULT_WEIGHTS
    return Path(hf_hub_download(repo_id=WEIGHTS_REPO, filename=WEIGHTS_FILENAME))


def make_handler(store, weights=None):
    """Sirve el HTML de centros y calcula los mapas de calor a demanda."""
    heatmap_lock = Lock()
    renderer = None

    @lru_cache(maxsize=64)
    def heatmap(image_path):
        nonlocal renderer
        if renderer is None:
            from src.labeling.centers.heatmaps import HeatmapRenderer

            renderer = HeatmapRenderer(resolve_weights(weights))
        return renderer.render(image_path)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data, content_type="application/json"):
            """
            Envía una respuesta HTTP con el contenido y tipo indicados.

            Args:
                code (int): Código de estado HTTP de la respuesta.
                data (object | bytes): Contenido serializable a JSON o bytes si se usa
                    otro tipo de contenido.
                content_type (str): Tipo MIME; application/json serializa data como JSON
                    UTF-8.

            Returns:
                None: No devuelve ningún valor.
            """
            if content_type == "application/json":
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            try:
                url = urlparse(self.path)
                if url.path == "/":
                    self.respond(
                        200,
                        Path(__file__).with_name("index.html").read_bytes(),
                        "text/html; charset=utf-8",
                    )
                elif url.path == "/api/heatmap":
                    self.serve_heatmap(url.query)
                elif url.path == "/api/records":
                    rows = store.read()
                    self.respond(200, [store.entry(r) for r in rows])
                elif url.path == "/api/image":
                    index = int(parse_qs(url.query)["index"][0])
                    rows = store.read()
                    if not 0 <= index < len(rows):
                        raise ValueError("Imagen inválida.")
                    # Decode and re-encode: browser EXIF rotation cannot alter coordinates.
                    with Image.open(store.image_path(rows[index])) as source:
                        buffer = BytesIO()
                        source.convert("RGB").save(buffer, "PNG")
                    self.respond(200, buffer.getvalue(), "image/png")
                else:
                    self.respond(404, {"error": "Ruta desconocida"})
            except (ValueError, KeyError, OSError, IndexError) as error:
                self.respond(400, {"error": str(error)})

        def do_POST(self):
            # Only same-origin requests may mutate this loopback-only server.
            """
            Atiende el guardado de anotaciones desde el visor local.

            Acepta JSON en /api/save de un origen permitido. Envía 409 ante conflictos
            de versión y 400 o 403 ante solicitudes inválidas.

            Returns:
                None: No devuelve ningún valor.
            """
            if (
                self.headers.get("Origin")
                not in (None, f"http://{self.headers.get('Host')}")
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                self.respond(403, {"error": "Origen no permitido"})
                return
            if (
                self.path != "/api/save"
                or self.headers.get("Content-Type") != "application/json"
            ):
                self.respond(400, {"error": "Solicitud inválida"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 5_000_000:
                    raise ValueError("Solicitud demasiado grande o vacía.")
                payload = json.loads(self.rfile.read(length))
                self.respond(200, store.save(payload))
            except storage.ConflictError as error:
                self.respond(409, {"error": str(error)})
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
                self.respond(400, {"error": str(error)})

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

            try:
                with heatmap_lock:
                    png = heatmap(image_path)
            except (FileNotFoundError, HfHubHTTPError) as error:
                self.log_error(
                    "No se pudo obtener el checkpoint de center-voting: %s", error
                )
                self.respond(
                    503,
                    {
                        "error": "No se pudo obtener el checkpoint. Revisá el acceso a Hugging Face o indicá un archivo local con --weights."
                    },
                )
                return
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                self.log_error("Error al generar el mapa de calor: %s", error)
                self.respond(
                    503,
                    {
                        "error": "No se pudo generar el mapa de calor. Revisá la salida del servidor."
                    },
                )
                return
            try:
                self.respond(200, png, "image/png")
            except (BrokenPipeError, ConnectionResetError):
                pass  # El navegador cambió de foto mientras se calculaba el mapa.

    return Handler


def main():
    """Procesa la línea de comandos e inicia el visor local de centros."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument(
        "--batches", type=Path, help="Archivo de asignaciones de reviewers"
    )
    groups.add_argument(
        "--round", type=Path, help="Archivo con los lotes de una ronda de repaso"
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        help="Carpeta de estado (por defecto: artifacts/centers)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Checkpoint local de center-voting. Por defecto usa el modelo de 25 épocas del proyecto.",
    )
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    review_round = args.round
    if (
        review_round is None
        and args.batches is None
        and args.metadata.resolve() == DEFAULT_METADATA.resolve()
    ):
        default_round = (
            args.state_dir or DEFAULT_STATE
        ) / "metadata_center_relabel_round.json"
        if default_round.is_file():
            review_round = default_round
    store = CenterStore(
        args.metadata,
        args.images,
        args.batches,
        args.state_dir,
        review_round=review_round,
    )
    visible = sum(tower not in EXCLUDED_TOWERS for tower, _ in store.assignments)
    print(
        f"{visible} imágenes. Abrí http://127.0.0.1:{args.port} (Ctrl+C para cerrar)",
        flush=True,
    )
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), make_handler(store, args.weights)
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
