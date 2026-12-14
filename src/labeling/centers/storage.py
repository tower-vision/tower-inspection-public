"""Persistencia de anotaciones y revisiones del visor de centros."""

import errno
import hashlib
import json
import os
import random
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

if os.name == "nt":
    import msvcrt
else:
    import fcntl

REVIEWERS = ("Cata", "Patru", "Mathi")
STATUSES = {"pending", "needs_review", "reviewed"}
REVIEW_FIELDS = (
    "status",
    "reviewer",
    "note",
    "rechecked",
    "rechecked_rounds",
    "ai_annotations",
)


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
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = stream.name
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def serialize_rows(rows, *, references_only=False):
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
    review = {
        "version": 1,
        "records": [
            {
                "tower_id": row["tower_id"],
                "file_name": row["file_name"],
                **{k: row[k] for k in REVIEW_FIELDS if k in row},
            }
            for row in rows
        ],
    }
    if references_only:
        review["references_only"] = True
    return (
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in labels
        ),
        json.dumps(review, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    )


def read_label_rows(metadata):
    """Lee el manifiesto y valida las claves del inventario."""
    rows = []
    keys = set()
    with metadata.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not {"tower_id", "file_name"} <= row.keys():
                raise ValueError(
                    f"Registro inválido en {metadata}, línea {line_number}."
                )
            key = (row["tower_id"], row["file_name"])
            if key in keys:
                raise ValueError(f"Registro duplicado en {metadata}: {key[1]}.")
            keys.add(key)
            rows.append(row)
    return rows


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


def read_label_reviews(metadata):
    """Lee las etiquetas y su estado en el mismo momento, sin editar el inventario."""
    with file_lock(metadata.with_suffix(".jsonl.lock")):
        if metadata.with_name(f"{metadata.stem}_transaction.json").exists():
            raise ValueError("Hay un guardado pendiente. Abrí el etiquetador y reintentá.")
        labels = read_label_rows(metadata)
        review_path = metadata.with_name(f"{metadata.stem}_review.json")
        review = json.loads(review_path.read_text(encoding="utf-8"))
    statuses = {
        (row["tower_id"], row["file_name"]): row["status"]
        for row in review["records"]
    }
    if (
        len(statuses) != len(review["records"])
        or statuses.keys() != {(row["tower_id"], row["file_name"]) for row in labels}
        or set(statuses.values()) - STATUSES
    ):
        raise ValueError(
            f"El estado de revisión no coincide con el inventario en {review_path}."
        )
    return [(row, statuses[row["tower_id"], row["file_name"]]) for row in labels]


class ConflictError(ValueError):
    pass


class Store:
    def __init__(self, metadata, images, batches, state_dir):
        """Inicializa los archivos de anotación y el estado del visor de centros."""
        self.metadata = Path(metadata).resolve()
        self.images = Path(images).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.review_path = self.state_dir / f"{self.metadata.stem}_review.json"
        self.lock_path = self.state_dir / f"{self.metadata.name}.lock"
        self.transaction_path = (
            self.state_dir / f"{self.metadata.stem}_transaction.json"
        )
        self.backup_dir = self.state_dir.parent / "manual_labeling_backups"
        # Keep isolated, external datasets self-contained as well.
        if self.state_dir == self.metadata.parent:
            self.backup_dir = self.state_dir / "manual_labeling_backups"
        self.batches_path = (
            Path(batches).resolve()
            if batches
            else self.state_dir / f"{self.metadata.stem}_reviewer_batches.json"
        )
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
                batches = {
                    "seed": seed,
                    "reviewers": list(REVIEWERS),
                    "assignments": [
                        {
                            "tower_id": tower,
                            "file_name": name,
                            "reviewer": REVIEWERS[i % len(REVIEWERS)],
                        }
                        for i, (tower, name) in enumerate(shuffled)
                    ],
                }
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        dir=self.batches_path.parent,
                        delete=False,
                    ) as stream:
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
            assignments = {
                (e["tower_id"], e["file_name"]): e["reviewer"] for e in entries
            }
            if (
                batches["reviewers"] != list(REVIEWERS)
                or len(assignments) != len(entries)
                or set(assignments) != set(keys)
                or any(name not in REVIEWERS for name in assignments.values())
            ):
                raise ValueError(
                    "El reparto de reviewers no coincide con el inventario. Revisá "
                    + str(self.batches_path)
                )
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
        return {
            "record": record,
            "version": version(record),
            "assigned_reviewer": self.assigned_reviewer(record),
        }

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
                raise ValueError(
                    "El guardado pendiente pertenece a otro archivo de anotaciones."
                )
            atomic_write(self.metadata, transaction["labels"])
            atomic_write(self.review_path, transaction["review"])
            self.transaction_path.unlink()

    def write_records(self, rows, *, references_only=False):
        """Guarda etiquetas y revisión en una transacción recuperable bajo bloqueo."""
        labels, review = serialize_rows(rows, references_only=references_only)
        atomic_write(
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

    def read_records(self):
        """
        Lee el inventario y combina sus registros con el archivo de revisión.

        Rechaza registros incompletos, claves duplicadas y archivos de revisión mal
        formados. Debe ejecutarse bajo el bloqueo del almacén.

        Returns:
            list[dict]: Registros en orden de lectura, con status=pending si no tenían
                estado.
        """
        rows = read_label_rows(self.metadata)
        if self.review_path.exists():
            review = json.loads(self.review_path.read_text(encoding="utf-8"))
            if review.get("version") != 1 or not isinstance(
                review.get("records"), list
            ):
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
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not path.is_relative_to(self.images)
        ):
            raise ValueError("Ruta de imagen inválida.")
        return path
