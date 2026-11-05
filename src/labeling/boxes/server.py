"""Local manual bounding-box editor. Run: python src/labeling/boxes/server.py."""
import argparse
from copy import deepcopy
from contextlib import contextmanager
import errno
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
import random
import secrets
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from datetime import datetime
from urllib.parse import urlparse, parse_qs

from PIL import Image

if os.name == "nt":
    import msvcrt
else:
    import fcntl

ROOT = Path(__file__).resolve().parents[3]
REVIEWERS = ("Cata", "Patru", "Mathi")
STATUSES = {"pending", "needs_review", "reviewed"}


@contextmanager
def file_lock(path):
    """Lock a file across processes on Windows, macOS, and Linux."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            # Windows byte-range locks require the requested byte to exist.
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()

            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.05)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def version(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


class ConflictError(ValueError):
    pass


class Store:
    def __init__(self, metadata, images, batches=None):
        self.metadata = Path(metadata).resolve()
        self.images = Path(images).resolve()
        self.batches_path = (Path(batches).resolve() if batches else
                             self.metadata.with_name(self.metadata.stem + "_reviewer_batches.json"))
        self.batches_path.parent.mkdir(parents=True, exist_ok=True)
        self.assignments = self.load_batches()

    def load_batches(self):
        """Create a single random partition and reuse it across restarts."""
        with file_lock(self.batches_path.with_suffix(".json.lock")):
            keys = sorted((r["tower_id"], r["file_name"]) for r in self.read())
            if not self.batches_path.exists():
                seed = secrets.randbits(64)
                shuffled = keys.copy()
                random.Random(seed).shuffle(shuffled)
                batches = {"seed": seed, "reviewers": list(REVIEWERS), "assignments": [
                    {"tower_id": tower, "file_name": name, "reviewer": REVIEWERS[i % len(REVIEWERS)]}
                    for i, (tower, name) in enumerate(shuffled)
                ]}
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.batches_path.parent, delete=False) as stream:
                        temporary = stream.name
                        json.dump(batches, stream, ensure_ascii=False, indent=2)
                        stream.write("\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, self.batches_path)
                finally:
                    if temporary and os.path.exists(temporary):
                        os.unlink(temporary)
            batches = json.loads(self.batches_path.read_text(encoding="utf-8"))
            entries = batches["assignments"]
            assignments = {(e["tower_id"], e["file_name"]): e["reviewer"] for e in entries}
            if (batches["reviewers"] != list(REVIEWERS) or len(assignments) != len(entries)
                    or set(assignments) != set(keys)
                    or any(name not in REVIEWERS for name in assignments.values())):
                raise ValueError("El reparto de reviewers no coincide con el inventario. Revisá " + str(self.batches_path))
            return assignments

    def assigned_reviewer(self, record):
        return self.assignments[(record["tower_id"], record["file_name"])]

    def entry(self, record):
        return {"record": record, "version": version(record),
                "assigned_reviewer": self.assigned_reviewer(record)}

    def read(self):
        with self.metadata.open(encoding="utf-8") as stream:
            rows = []
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or "tower_id" not in row or "file_name" not in row:
                    raise ValueError(f"Registro inválido en {self.metadata}, línea {line_number}: se esperaba un objeto con tower_id y file_name.")
                rows.append(row)
        keys = [(r["tower_id"], r["file_name"]) for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("El archivo tiene registros duplicados.")
        return rows

    def image_path(self, record):
        relative = PurePosixPath(record["file_name"])
        path = (self.images / str(relative)).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(self.images):
            raise ValueError("Ruta de imagen inválida.")
        return path

    def save(self, payload):
        # A separate lock survives atomic replacement of the metadata file.
        with file_lock(self.metadata.with_suffix(".jsonl.lock")):
            rows = self.read()
            index = payload["index"]
            if type(index) is not int or not 0 <= index < len(rows):
                raise ValueError("Imagen inválida.")
            original = rows[index]
            if payload.get("version") != version(original):
                raise ConflictError("Otra sesión modificó esta imagen. Recargá antes de continuar.")
            reviewer = payload.get("reviewer", "")
            if reviewer not in REVIEWERS:
                raise ValueError("Seleccioná Cata, Patru o Mathi como reviewer.")
            if reviewer != self.assigned_reviewer(original):
                raise ValueError("Esta imagen pertenece al lote de " + self.assigned_reviewer(original) + ".")
            status = payload.get("status")
            if status not in STATUSES:
                raise ValueError("Estado inválido.")
            note = payload.get("note", "")
            if not isinstance(note, str) or (status == "needs_review" and not note.strip()):
                raise ValueError("Agregá una nota para indicar qué falta revisar.")
            objects = payload.get("objects", {})
            boxes = objects.get("bbox")
            if not isinstance(boxes, list):
                raise ValueError("Las cajas deben ser una lista.")
            with Image.open(self.image_path(original)) as image:
                width, height = image.size
            if (original["width"], original["height"]) != (width, height):
                raise ValueError("Las dimensiones del metadata no coinciden con la imagen original.")
            seen = set()
            for box in boxes:
                if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
                    raise ValueError("Caja inválida.")
                x, y, w, h = box
                if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
                    raise ValueError("La caja está fuera de la imagen o no tiene área.")
                if tuple(box) in seen:
                    raise ValueError("Hay cajas duplicadas.")
                seen.add(tuple(box))
            updated = deepcopy(original)
            updated_objects = {**original["objects"], "bbox": boxes}
            updated_objects.pop("categories", None)
            updated.update(objects=updated_objects, status=status, reviewer=reviewer.strip())
            if note.strip():
                updated["note"] = note.strip()
            else:
                updated.pop("note", None)
            rows[index] = updated
            backup_dir = self.metadata.parent / "manual_labeling_backups"
            backup_dir.mkdir(exist_ok=True)
            backup = backup_dir / f"{self.metadata.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.jsonl"
            shutil.copy2(self.metadata, backup)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.metadata.parent, delete=False) as stream:
                    temporary = stream.name
                    for record in rows:
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.metadata)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
            return self.entry(updated)


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data, content_type="application/json"):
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
                    self.respond(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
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
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}") or self.headers.get("Sec-Fetch-Site") == "cross-site":
                self.respond(403, {"error": "Origen no permitido"})
                return
            if self.path != "/api/save" or self.headers.get("Content-Type") != "application/json":
                self.respond(400, {"error": "Solicitud inválida"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 5_000_000:
                    raise ValueError("Solicitud demasiado grande o vacía.")
                payload = json.loads(self.rfile.read(length))
                self.respond(200, store.save(payload))
            except ConflictError as error:
                self.respond(409, {"error": str(error)})
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
                self.respond(400, {"error": str(error)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "artifacts/metadata.jsonl")
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--batches", type=Path, help="Archivo de asignaciones de reviewers")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    batches = args.batches
    if batches is None and args.metadata.resolve() == (ROOT / "artifacts/metadata.jsonl").resolve():
        batches = ROOT / "artifacts/boxes/metadata_reviewer_batches.json"
    store = Store(args.metadata, args.images, batches)
    print(f"{len(store.read())} imágenes. Abrí http://127.0.0.1:{args.port} (Ctrl+C para cerrar)", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
