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
REVIEW_FIELDS = ("status", "reviewer", "note")


def atomic_write(path, body):
    """
    Reemplaza un archivo de texto mediante una escritura atómica.

    Sincroniza el archivo temporal con disco y lo elimina si falla el reemplazo.

    Args:
        path (Path): Archivo de destino cuyo directorio padre ya debe existir.
        body (str): Texto completo que se escribe en UTF-8 antes de reemplazar el
            destino.

    Returns:
        None: No devuelve ningún valor.
    """
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = stream.name
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def serialize_rows(rows):
    """
    Separa las anotaciones del modelo del contexto de revisión del visor.

    Args:
        rows (list[dict]): Registros con etiquetas y campos opcionales status, reviewer
            y note.

    Returns:
        tuple[str, str]: Texto JSONL de etiquetas y texto JSON de revisión con versión
            1.
    """
    labels = [{k: v for k, v in row.items() if k not in REVIEW_FIELDS} for row in rows]
    review = {"version": 1, "records": [
        {"tower_id": row["tower_id"], "file_name": row["file_name"],
         **{k: row[k] for k in REVIEW_FIELDS if k in row}}
        for row in rows
    ]}
    return (
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in labels),
        json.dumps(review, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    )


@contextmanager
def file_lock(path):
    """
    Bloquea un archivo entre procesos hasta salir del contexto.

    Args:
        path (Path): Archivo de bloqueo; su directorio padre ya debe existir.

    Returns:
        AbstractContextManager[None]: Contexto de exclusión mutua compatible con
            Windows, macOS y Linux.
    """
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
    """
    Calcula una versión de un registro para detectar ediciones concurrentes.

    Args:
        record (dict): Registro serializable a JSON cuya versión se desea obtener.

    Returns:
        str: Hash SHA-256 hexadecimal del JSON con las claves ordenadas.
    """
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


class ConflictError(ValueError):
    pass


class Store:
    def __init__(self, metadata, images, batches=None, state_dir=None):
        """
        Inicializa el almacén de anotaciones, revisiones y lotes de revisores.

        Crea los directorios de estado necesarios y carga o genera el reparto
        persistente de revisores. Los inventarios alternativos del proyecto usan una
        subcarpeta propia dentro de artifacts/boxes.

        Args:
            metadata (Path | str): Ruta al inventario JSONL de imágenes y cajas.
            images (Path | str): Carpeta raíz de las imágenes originales.
            batches (Path | str | None): Archivo de asignaciones de revisores; None usa
                uno dentro de state_dir.
            state_dir (Path | str | None): Carpeta del estado del visor. None usa
                artifacts/boxes para datos del proyecto y la carpeta del inventario para
                datos externos.

        Returns:
            None: No devuelve ningún valor.
        """
        self.metadata = Path(metadata).resolve()
        self.images = Path(images).resolve()
        if state_dir is None:
            if self.metadata.is_relative_to(ROOT / "data"):
                state_dir = ROOT / "artifacts/boxes"
                if self.metadata != ROOT / "data/annotations/metadata.jsonl":
                    identifier = hashlib.sha256(str(self.metadata).encode()).hexdigest()[:12]
                    state_dir = state_dir / f"{self.metadata.stem}-{identifier}"
            else:
                state_dir = self.metadata.parent
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.review_path = self.state_dir / f"{self.metadata.stem}_review.json"
        self.lock_path = self.state_dir / f"{self.metadata.name}.lock"
        self.transaction_path = self.state_dir / f"{self.metadata.stem}_transaction.json"
        self.backup_dir = self.state_dir.parent / "manual_labeling_backups"
        # Keep isolated, external datasets self-contained as well.
        if self.state_dir == self.metadata.parent:
            self.backup_dir = self.state_dir / "manual_labeling_backups"
        self.batches_path = (Path(batches).resolve() if batches else
                             self.state_dir / f"{self.metadata.stem}_reviewer_batches.json")
        self.batches_path.parent.mkdir(parents=True, exist_ok=True)
        self.assignments = self.load_batches()

    def load_batches(self):
        """
        Carga un reparto persistente o crea una partición aleatoria de revisores.

        Protege la creación con un bloqueo y valida que las asignaciones coincidan con
        el inventario y con los revisores disponibles.

        Returns:
            dict[tuple[str, str], str]: Revisor asignado a cada par (tower_id,
                file_name).
        """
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
        """
        Obtiene el revisor asignado a una imagen del inventario.

        Args:
            record (dict): Registro que contiene tower_id y file_name.

        Returns:
            str: Nombre del revisor asignado.
        """
        return self.assignments[(record["tower_id"], record["file_name"])]

    def entry(self, record):
        """
        Prepara un registro con su versión y revisor para enviarlo al visor.

        Args:
            record (dict): Registro de anotaciones combinado con su estado de revisión.

        Returns:
            dict: Entrada con record, version y assigned_reviewer.
        """
        return {"record": record, "version": version(record),
                "assigned_reviewer": self.assigned_reviewer(record)}

    def read(self):
        """
        Lee anotaciones y revisiones bajo un bloqueo entre procesos.

        Recupera primero cualquier guardado interrumpido.

        Returns:
            list[dict]: Registros combinados con su contexto de revisión.
        """
        with file_lock(self.lock_path):
            self.recover_transaction()
            return self.read_records()

    def recover_transaction(self):
        """
        Completa un guardado interrumpido de etiquetas y estado de revisión.

        Debe ejecutarse bajo el bloqueo del almacén. Comprueba a qué inventario
        pertenece la transacción, escribe ambos archivos y elimina el registro
        pendiente.

        Returns:
            None: No devuelve ningún valor.
        """
        if self.transaction_path.exists():
            transaction = json.loads(self.transaction_path.read_text(encoding="utf-8"))
            if transaction["metadata_path"] != str(self.metadata):
                raise ValueError("El guardado pendiente pertenece a otro archivo de anotaciones.")
            atomic_write(self.metadata, transaction["labels"])
            atomic_write(self.review_path, transaction["review"])
            self.transaction_path.unlink()

    def read_records(self):
        """
        Lee el inventario y combina sus registros con el archivo de revisión.

        Rechaza registros incompletos, claves duplicadas y archivos de revisión mal
        formados. Debe ejecutarse bajo el bloqueo del almacén.

        Returns:
            list[dict]: Registros en orden de lectura, con status=pending si no tenían
                estado.
        """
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
        if self.review_path.exists():
            review = json.loads(self.review_path.read_text(encoding="utf-8"))
            if review.get("version") != 1 or not isinstance(review.get("records"), list):
                raise ValueError("El archivo de revisión no tiene un formato válido.")
            states = {(r["tower_id"], r["file_name"]): r for r in review["records"]}
            for row in rows:
                state = states.get((row["tower_id"], row["file_name"]))
                if state is not None:
                    for key in REVIEW_FIELDS:
                        row.pop(key, None)
                    row.update({k: state[k] for k in REVIEW_FIELDS if k in state})
        for row in rows:
            row.setdefault("status", "pending")
        return rows

    def image_path(self, record):
        """
        Resuelve la ruta de una imagen dentro de la raíz del dataset.

        Lanza ValueError si la ruta es absoluta, contiene .. o escapa de la raíz.

        Args:
            record (dict): Registro cuyo file_name es una ruta relativa POSIX.

        Returns:
            Path: Ruta absoluta de la imagen.
        """
        relative = PurePosixPath(record["file_name"])
        path = (self.images / str(relative)).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(self.images):
            raise ValueError("Ruta de imagen inválida.")
        return path

    def save(self, payload):
        # Viewer locks and recovery files stay outside the model dataset.
        """
        Valida y guarda cajas y revisión con respaldo y control de versiones.

        Exige el revisor asignado y cajas válidas para las dimensiones de la imagen. Un
        estado needs_review requiere nota. Lanza ConflictError si otra sesión modificó
        el registro y ValueError para ediciones inválidas. Conserva los campos ajenos a
        la edición y guarda etiquetas y revisión en archivos separados.

        Args:
            payload (dict): Edición con index, version, reviewer, status, objects.bbox y
                note opcional. Las cajas son [x, y, ancho, alto] en píxeles.

        Returns:
            dict: Entrada actualizada con record, version y assigned_reviewer.
        """
        with file_lock(self.lock_path):
            self.recover_transaction()
            rows = self.read_records()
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
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            backup = self.backup_dir / f"{self.metadata.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.jsonl"
            atomic_write(backup, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
            rows[index] = updated
            labels, review = serialize_rows(rows)
            atomic_write(self.transaction_path, json.dumps({
                "metadata_path": str(self.metadata), "labels": labels, "review": review,
            }, ensure_ascii=False, allow_nan=False))
            self.recover_transaction()
            return self.entry(updated)


def make_handler(store):
    """
    Crea el manejador HTTP del visor de cajas para un almacén.

    Args:
        store (Store): Almacén usado para consultar imágenes y guardar sus anotaciones.

    Returns:
        type[BaseHTTPRequestHandler]: Clase de manejador vinculada al almacén.
    """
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
            """
            Atiende consultas de la interfaz, los registros y las imágenes.

            Sirve /, /api/records y /api/image?index=...; recodifica las imágenes a PNG
            para conservar las coordenadas sin rotación EXIF. Envía 404 para rutas
            desconocidas y 400 para consultas inválidas.

            Returns:
                None: No devuelve ningún valor.
            """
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
            """
            Atiende el guardado de anotaciones desde el visor local.

            Acepta JSON en /api/save de un origen permitido. Envía 409 ante conflictos
            de versión y 400 o 403 ante solicitudes inválidas.

            Returns:
                None: No devuelve ningún valor.
            """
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
    """
    Procesa la línea de comandos e inicia el visor local de cajas.

    Escucha en 127.0.0.1 y cierra el servidor al recibir Ctrl+C.

    Returns:
        None: No devuelve ningún valor.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/annotations/metadata.jsonl")
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--batches", type=Path, help="Archivo de asignaciones de reviewers")
    parser.add_argument("--state-dir", type=Path, help="Carpeta de estado del visor (por defecto: artifacts/boxes para el dataset principal)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    store = Store(args.metadata, args.images, args.batches, args.state_dir)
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
