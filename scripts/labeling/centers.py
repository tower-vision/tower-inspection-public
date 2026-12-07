"""Visor local para marcar a mano los centros de coating_loss.

Uso, desde la raíz del repositorio:
    .venv/bin/python scripts/labeling/centers.py

"""

import argparse
import base64
import json
import math
import sys
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from os.path import relpath
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "src/labeling/centers/index.html"
DEFAULT_METADATA = ROOT / "data/annotations/center_detection/metadata_center.jsonl"
DEFAULT_STATE = ROOT / "artifacts/centers"
DEFAULT_COMPARISONS = (
    DEFAULT_STATE / "Etiquetas-IA-train-revision.jsonl",
    DEFAULT_STATE / "Etiquetas-IA-val-revision.jsonl",
)

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from config.dataset import EXCLUDED_TOWERS, REVIEW_EXCLUDED_TOWERS
from src.labeling.centers import storage, synthetic
from src.utils.config import center_voting_checkpoint

REVIEWERS = storage.REVIEWERS
RELABEL_REVIEWER = "Mathi"


def image_key(record):
    return record["tower_id"], record["file_name"]


def centers_by_image(rows):
    return {image_key(row): row["objects"]["center"] for row in rows}


def check_regions(regions, width, height):
    if not isinstance(regions, list):
        raise TypeError("Las zonas dudosas deben ser una lista de rectángulos.")
    for box in regions:
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in box
            )
        ):
            raise ValueError("Zona dudosa inválida.")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Hay una zona dudosa fuera de la imagen o sin área.")


def check_points(points, width, height):
    seen = set()
    for point in points:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
        ):
            raise ValueError("Centro inválido.")
        x, y = point
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Hay un centro fuera de la imagen.")
        if tuple(point) in seen:
            raise ValueError("Hay centros duplicados.")
        seen.add(tuple(point))


def load_comparison(path, inventory):
    """Valida las propuestas y las asocia con las fotos del inventario."""
    by_image = {image_key(row): row for row in inventory}
    comparison = {}
    for row in storage.read_label_rows(path):
        key = image_key(row)
        original = by_image.get(key)
        if original is None or row.get("split") != original.get("split"):
            raise ValueError(
                f"La foto de la comparación no coincide con el inventario: {key[1]}"
            )
        width, height = original["width"], original["height"]
        if (row.get("width"), row.get("height")) != (width, height):
            raise ValueError(
                f"Las dimensiones de la comparación no coinciden: {key[1]}"
            )
        regions = row.get("ignore_regions_xyxy", [])
        check_regions(regions, width, height)
        centers = row["objects"]["center"]
        if not isinstance(centers, list):
            raise TypeError(
                f"Los centros de la comparación deben ser una lista: {key[1]}"
            )
        check_points(centers, width, height)
        comparison[key] = {
            "centers": centers,
            "regions": regions,
            "visibility": row.get("visibility"),
            "note": row.get("note", ""),
        }
    return comparison


class CenterStore(storage.Store):
    """Almacén de puntos [x, y] y revisiones."""

    @staticmethod
    def visible_records(rows):
        return [row for row in rows if row["tower_id"] not in REVIEW_EXCLUDED_TOWERS]

    def read_visible(self):
        return self.visible_records(self.read())

    def __init__(
        self,
        metadata,
        images,
        batches=None,
        state_dir=None,
        *,
        review_round=None,
        reference_metadata=None,
        comparison_paths=(),
    ):
        if sum(p is not None for p in (batches, review_round, reference_metadata)) > 1:
            raise ValueError("Elegí un reparto, una ronda de repaso o el reetiquetado.")
        self.reference_metadata = reference_metadata
        self.references = {}
        self.comparison_paths = comparison_paths
        self.comparison = {}
        self.fixed_reviewer = (
            RELABEL_REVIEWER if reference_metadata is not None else None
        )
        if (
            reference_metadata is not None
            and metadata.resolve() == reference_metadata.resolve()
        ):
            raise ValueError(
                "La carpeta de reetiquetado debe ser distinta de la original."
            )
        self.round_path = Path(review_round) if review_round is not None else None
        self.round_id = None
        self.round_priorities = {}
        super().__init__(metadata, images, batches, state_dir or DEFAULT_STATE)

    def load_batches(self):
        if self.fixed_reviewer:
            return {image_key(row): self.fixed_reviewer for row in self.load_relabel()}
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

    def load_relabel(self):
        """Prepara el manifiesto editable a partir de un inventario de solo lectura."""
        source_rows = storage.read_label_rows(self.reference_metadata)
        self.references = centers_by_image(source_rows)
        self.comparison = {}
        for path in self.comparison_paths:
            proposals = load_comparison(path, source_rows)
            if repeated := self.comparison.keys() & proposals.keys():
                _, name = min(repeated)
                raise ValueError(f"Foto repetida en los JSONL de comparación: {name}")
            self.comparison.update(proposals)
        with storage.file_lock(self.lock_path):
            self.recover_transaction()
            if self.metadata.exists():
                rows = self.read_records()
                if (
                    self.review_path.is_file()
                    and json.loads(self.review_path.read_text(encoding="utf-8")).get(
                        "references_only"
                    )
                    is True
                ):
                    if self.import_comparison(rows):
                        self.write_records(rows, references_only=True)
                    return rows
                self.migrate_relabel(rows)
            else:
                image_root = Path(relpath(self.images, self.metadata.parent)).as_posix()
                rows = [
                    {
                        **{
                            k: v
                            for k, v in row.items()
                            if k not in storage.REVIEW_FIELDS
                            and k != "ignore_regions_xyxy"
                        },
                        "image_root": image_root,
                        "center_source": None,
                        "objects": {**row["objects"], "center": [], "ignore": []},
                        "status": "pending",
                    }
                    for row in source_rows
                ]
            self.import_comparison(rows)
            self.write_records(rows, references_only=True)
            return rows

    def import_comparison(self, rows):
        """Incorpora las propuestas una vez por foto sin revisión completa."""
        pending = []
        for row in rows:
            proposals = self.comparison.get(image_key(row))
            if (
                row["status"] != "reviewed"
                and "ai_annotations" not in row
                and proposals
                and (proposals["centers"] or proposals["regions"])
            ):
                pending.append((row, proposals))
        if pending and self.metadata.exists():
            self.backup(rows, stem=f"{self.metadata.stem}_before_ai_import")

        for row, proposals in pending:
            objects = row["objects"]
            points = {
                tuple(point) for point in objects["center"] + objects.get("ignore", [])
            }
            ai_centers = [
                point for point in proposals["centers"] if tuple(point) not in points
            ]
            existing_regions = row.get("ignore_regions_xyxy", [])
            ai_regions = []
            for box in proposals["regions"]:
                if box not in existing_regions and box not in ai_regions:
                    ai_regions.append(box)
            objects["center"].extend(ai_centers)
            if ai_regions:
                row["ignore_regions_xyxy"] = existing_regions + ai_regions
            row["ai_annotations"] = {"centers": ai_centers, "regions": ai_regions}
        return bool(pending)

    def migrate_relabel(self, rows):
        """Retira los centros heredados de la copia anterior y conserva las correcciones."""
        backups = sorted(self.backup_dir.glob(f"{self.metadata.stem}-*.jsonl"))
        # La primera copia del visor anterior precede a la primera edición.
        baseline = (
            centers_by_image(storage.read_label_rows(backups[0]))
            if backups
            else self.references
        )
        self.backup(rows, stem=f"{self.metadata.stem}_before_relabel")
        for row in rows:
            prior = baseline.get(
                image_key(row), self.references.get(image_key(row), ())
            )
            inherited = set(map(tuple, prior))
            points = row["objects"]["center"]
            new_points = [point for point in points if tuple(point) not in inherited]
            if len(new_points) != len(points) and row["status"] == "reviewed":
                row["status"] = "pending"
            row["objects"]["center"] = new_points
            row["center_source"] = (
                "manual" if new_points or row["status"] == "reviewed" else None
            )

    def assigned_reviewer(self, record):
        if record["tower_id"] in REVIEW_EXCLUDED_TOWERS:
            return None
        if not self.fixed_reviewer and record["tower_id"] in EXCLUDED_TOWERS:
            return None
        if self.round_id is None:
            return super().assigned_reviewer(record)
        return self.assignments.get((record["tower_id"], record["file_name"]))

    def entry(self, record):
        """Agrega el progreso de la ronda al registro del visor."""
        entry = super().entry(record)
        if record["status"] == "reviewed":
            entry["synthetic_batch"] = (
                entry["assigned_reviewer"] or record.get("reviewer") or "Sin lote"
            )
            entry["synthetic_train"] = (
                record["split"] == "train" and record["tower_id"] not in EXCLUDED_TOWERS
            )
        if self.fixed_reviewer:
            entry["reference_centers"] = self.references.get(image_key(record), [])
            if (comparison := self.comparison.get(image_key(record))) is not None:
                entry["comparison"] = comparison
        priority = self.round_priorities.get((record["tower_id"], record["file_name"]))
        if priority is not None:
            entry["round_priority"] = priority
            entry["record"] = {
                **record,
                "rechecked": self.round_id in record.get("rechecked_rounds", ()),
            }
        return entry

    def backup(self, rows, *, stem=None):
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        backup = (
            self.backup_dir
            / f"{stem or self.metadata.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.jsonl"
        )
        storage.atomic_write(
            backup,
            "".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                for row in rows
            ),
        )

    def save(self, payload):
        """Valida y guarda los centros, el estado y la nota de una imagen.

        Los puntos son [x, y] en píxeles de la foto original. Al marcar la imagen
        como revisada, center_source pasa a "manual".
        """
        with storage.file_lock(self.lock_path):
            self.recover_transaction()
            rows = self.read_records()
            visible = self.visible_records(rows)
            index = payload["index"]
            if type(index) is not int or not 0 <= index < len(visible):
                raise ValueError("Imagen inválida.")
            original = visible[index]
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
            objects = payload.get("objects", {})
            centers = objects.get("center")
            ignored = objects.get("ignore", original["objects"].get("ignore", []))
            if not isinstance(centers, list) or not isinstance(ignored, list):
                raise TypeError("Los centros confirmados y dudosos deben ser listas.")
            with Image.open(self.image_path(original)) as image:
                width, height = image.size
            if (original["width"], original["height"]) != (width, height):
                raise ValueError(
                    "Las dimensiones del manifiesto no coinciden con la imagen original."
                )
            check_points(centers + ignored, width, height)
            updated = deepcopy(original)
            if "ignore_regions_xyxy" in payload:
                regions = payload["ignore_regions_xyxy"]
                check_regions(regions, width, height)
                if regions:
                    updated["ignore_regions_xyxy"] = regions
                else:
                    updated.pop("ignore_regions_xyxy", None)

            updated["objects"] = {**original["objects"], "center": centers}
            if ignored or "ignore" in original["objects"]:
                updated["objects"]["ignore"] = ignored
            ai_centers = set()
            if self.fixed_reviewer and "ai_annotations" in original:
                provenance = payload.get("ai_annotations", original["ai_annotations"])
                if not isinstance(provenance, dict) or not isinstance(
                    provenance.get("centers"), list
                ):
                    raise ValueError("Origen de las marcas de IA inválido.")
                check_points(provenance["centers"], width, height)
                check_regions(provenance.get("regions"), width, height)
                ai_centers = set(map(tuple, provenance["centers"]))
                updated["ai_annotations"] = {
                    "centers": [
                        point
                        for point in centers + ignored
                        if tuple(point) in ai_centers
                    ],
                    "regions": [
                        box
                        for box in updated.get("ignore_regions_xyxy", [])
                        if box in provenance["regions"]
                    ],
                }
            updated.update(status=status, reviewer=reviewer)
            if status == "reviewed":
                updated["center_source"] = "manual"
            elif self.fixed_reviewer:
                updated["center_source"] = (
                    "manual"
                    if any(tuple(point) not in ai_centers for point in centers)
                    else None
                )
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
            self.backup(rows)
            rows[rows.index(original)] = updated
            self.write_records(rows, references_only=bool(self.fixed_reviewer))
            return self.entry(updated)


def make_handler(store, weights=None):
    """Sirve el HTML de centros y calcula los mapas de calor a demanda."""
    heatmap_lock = Lock()
    renderer = None
    synthetic_dir = store.metadata.parent / "synthetic_brush"
    batch_dir = synthetic_dir / synthetic.BATCH_FOLDER

    @lru_cache(maxsize=64)
    def heatmap(image_path):
        nonlocal renderer
        if renderer is None:
            from src.labeling.centers.heatmaps import HeatmapRenderer

            renderer = HeatmapRenderer(center_voting_checkpoint(ROOT, weights))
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
                        INDEX.read_bytes(),
                        "text/html; charset=utf-8",
                    )
                elif url.path == "/api/heatmap":
                    self.serve_heatmap(url.query)
                elif url.path == "/api/records":
                    rows = store.read_visible()
                    batch_keys = {synthetic.batch_key(row) for row in synthetic.batch_rows(batch_dir)}
                    self.respond(200, [
                        {**store.entry(r), "scratch_batch": image_key(r) in batch_keys}
                        for r in rows
                    ])
                elif url.path in {"/api/synthetic/batch", "/api/synthetic/batch/image"}:
                    query = parse_qs(url.query)
                    original = self.synthetic_source(int(query["index"][0]))
                    row = next((row for row in synthetic.batch_rows(batch_dir)
                                if synthetic.batch_key(row) == image_key(original)), None)
                    if row is None:
                        raise ValueError("Esta imagen ya no tiene una variante en el lote.")
                    version = storage.version(row)
                    if url.path.endswith("/image"):
                        if query.get("version", [None])[0] != version:
                            raise ValueError("El lote cambió. Volvé a abrir la imagen.")
                        self.respond(200, (batch_dir / row["file_name"]).read_bytes(), "image/png")
                    else:
                        self.respond(200, {"version": version, "marks": [
                            {
                                "label": synthetic.PRESETS[stroke["kind"]]["label"],
                                "width": stroke["width"],
                                "intensity": stroke["intensity"],
                                "centers": centers,
                            }
                            for stroke, centers in zip(row["strokes"], row["stroke_centers"], strict=True)
                        ]})
                elif url.path == "/api/session":
                    self.respond(
                        200,
                        {
                            "reviewer": store.fixed_reviewer,
                            "heatmap": not store.fixed_reviewer or weights is not None,
                            "comparison": bool(store.comparison),
                            "brushes": [
                                {"kind": key, "label": value["label"], "width": value["width"]}
                                for key, value in synthetic.PRESETS.items()
                            ],
                            "brush_colors": [
                                {"color": key, "label": label}
                                for key, (label, _) in synthetic.BRUSH_COLORS.items()
                            ],
                            "max_strokes": synthetic.MAX_STROKES,
                            "max_stroke_points": synthetic.MAX_POINTS,
                        },
                    )
                elif url.path == "/api/image":
                    index = int(parse_qs(url.query)["index"][0])
                    rows = store.read_visible()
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

            Acepta JSON para guardar anotaciones y generar variantes sintéticas.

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
                self.path not in {"/api/save", "/api/synthetic/preview", "/api/synthetic/save",
                                  "/api/synthetic/batch/remove"}
                or self.headers.get("Content-Type") != "application/json"
            ):
                self.respond(400, {"error": "Solicitud inválida"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 5_000_000:
                    raise ValueError("Solicitud demasiado grande o vacía.")
                payload = json.loads(self.rfile.read(length))
                result = store.save(payload) if self.path == "/api/save" else self.synthetic(payload)
                self.respond(200, result)
            except storage.ConflictError as error:
                self.respond(409, {"error": str(error)})
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
                self.respond(400, {"error": str(error)})

        def synthetic_source(self, index):
            rows = store.read_visible()
            if type(index) is not int or not 0 <= index < len(rows):
                raise ValueError("Imagen inválida.")
            return rows[index]

        def synthetic(self, payload):
            original = self.synthetic_source(payload["index"])
            if payload.get("version") != storage.version(original):
                raise storage.ConflictError(
                    "Se actualizaron las anotaciones de la foto base. Recargá el visor."
                )
            if original["status"] != "reviewed":
                raise ValueError("Elegí una imagen revisada para crear una variante.")
            image_path = store.image_path(original)
            if self.path == "/api/synthetic/batch/remove":
                return {"remaining": synthetic.remove_batch_stroke(
                    batch_dir, image_path, original, payload["batch_version"], payload["stroke_index"],
                )}
            if self.path == "/api/synthetic/save":
                result = synthetic.save_variant(synthetic_dir, image_path, original, payload["strokes"])
                if synthetic_dir.is_relative_to(ROOT):
                    result["manifest"] = Path(result["manifest"]).relative_to(ROOT).as_posix()
                return result

            size = original["width"], original["height"]
            stroke = synthetic.validate_stroke(payload["stroke"], size)
            with Image.open(image_path) as photo:
                if photo.size != size:
                    raise ValueError("Las dimensiones no coinciden con el manifiesto.")
                patch, offset, centers = synthetic.render_stroke(photo.convert("RGB"), stroke)
            buffer = BytesIO()
            patch.save(buffer, "PNG", compress_level=1)
            return {
                "png": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "box": [*offset, *patch.size],
                "centers": centers,
            }

        def serve_heatmap(self, query):
            try:
                index = int(parse_qs(query)["index"][0])
                rows = store.read_visible()
                if not 0 <= index < len(rows):
                    raise ValueError("Imagen inválida.")
                image_path = store.image_path(rows[index])
            except (ValueError, KeyError, OSError) as error:
                self.respond(400, {"error": str(error)})
                return

            try:
                with heatmap_lock:
                    png = heatmap(image_path)
            except FileNotFoundError as error:
                self.log_error(
                    "No se pudo obtener el checkpoint de center-voting: %s", error
                )
                self.respond(
                    503,
                    {"error": str(error)},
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
    groups.add_argument(
        "--relabel-mathi",
        type=Path,
        metavar="CARPETA",
        help="Asigna todas las fotos a Mathi y guarda las nuevas etiquetas en CARPETA.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        help="Carpeta de estado (por defecto: artifacts/centers)",
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        action="append",
        help="JSONL de propuestas y zonas dudosas. Se puede repetir para cargar varios.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Checkpoint local. Por defecto usa el mejor de la receta de referencia.",
    )
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    metadata = args.metadata
    state_dir = args.state_dir
    review_round = args.round
    comparison_paths = args.comparison or ()
    if comparison_paths and args.relabel_mathi is None:
        parser.error("--comparison requiere --relabel-mathi.")
    if args.relabel_mathi is not None:
        if state_dir is not None:
            parser.error("--relabel-mathi guarda el estado en la misma CARPETA.")
        state_dir = args.relabel_mathi.resolve()
        metadata = state_dir / metadata.name
        if (
            not comparison_paths
            and args.metadata.resolve() == DEFAULT_METADATA.resolve()
        ):
            comparison_paths = tuple(
                path for path in DEFAULT_COMPARISONS if path.is_file()
            )
    elif (
        review_round is None
        and args.batches is None
        and args.metadata.resolve() == DEFAULT_METADATA.resolve()
    ):
        default_round = (
            args.state_dir or DEFAULT_STATE
        ) / "metadata_center_relabel_round.json"
        if default_round.is_file():
            review_round = default_round
    try:
        store = CenterStore(
            metadata,
            args.images,
            args.batches,
            state_dir,
            review_round=review_round,
            reference_metadata=args.metadata
            if args.relabel_mathi is not None
            else None,
            comparison_paths=comparison_paths,
        )
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    visible = sum(bool(store.assigned_reviewer(row)) for row in store.read_visible())
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), make_handler(store, args.weights)
    )
    print(
        f"{visible} imágenes. Abrí http://127.0.0.1:{server.server_port} (Ctrl+C para cerrar)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
