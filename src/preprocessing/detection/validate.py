"""Validación del inventario y las anotaciones, sin modificar los originales."""

import json
import math
from pathlib import Path, PurePosixPath

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
def validate_metadata(metadata_path: str, images_dir: str):
    """
    Valida el inventario JSONL y sus imágenes sin modificar los originales.

    Acumula errores de rutas, dimensiones, cajas y registros para revisar todo el
    inventario. Las líneas con JSON inválido cuentan como registros inválidos; las
    vacías se ignoran. Las imágenes se decodifican sin aplicar orientación EXIF: las
    cajas usan la matriz original de píxeles. No selecciona particiones ni corrige
    registros. Los errores de apertura o lectura del JSONL y de una raíz inexistente se
    propagan como excepciones de E/S.

    Args:
        metadata_path (str): Archivo JSONL con una imagen por línea no vacía.
        images_dir (str): Raíz desde la que se resuelve cada file_name; debe existir.

    Returns:
        dict: Informe con valid, total_records, valid_records, invalid_records y errors.
            Cada error incluye line (desde 1), file_name, field y message; un archivo
            vacío usa line=None.
    """
    images_dir = Path(images_dir).resolve()
    if not images_dir.is_dir():
        raise NotADirectoryError(f"No existe la carpeta de imágenes: {images_dir}")

    errors = []
    total_records = 0
    invalid_records = 0
    seen_paths = {}

    def add_error(line, file_name, field, message):
        """
        Añade un error de validación al informe acumulado.

        Args:
            line (int | None): Número de línea desde 1; None indica un error del archivo
                completo.
            file_name (str | None): Ruta declarada de la imagen, si se puede
                identificar.
            field (str): Campo que incumple la validación.
            message (str): Descripción del problema encontrado.

        Returns:
            None: No devuelve ningún valor.
        """
        errors.append(
            dict(line=line, file_name=file_name, field=field, message=message)
        )

    with Path(metadata_path).open(encoding="utf-8") as stream:
        total_lines = sum(1 for _ in stream)
        stream.seek(0)
        for line_number, line in tqdm(
            enumerate(stream, start=1),
            total=total_lines,
            desc="Validando metadatos",
            unit="línea",
        ):
            if not line.strip():
                continue
            total_records += 1
            previous_errors = len(errors)
            try:
                record = json.loads(line)
            except (ValueError, RecursionError) as exc:
                add_error(line_number, None, "record", f"JSON inválido: {exc}")
                invalid_records += 1
                continue
            if not isinstance(record, dict):
                add_error(
                    line_number, None, "record", "El registro debe ser un objeto JSON."
                )
                invalid_records += 1
                continue

            file_name = record.get("file_name")
            name = file_name if isinstance(file_name, str) else None

            def error(field, message):
                """
                Registra un error asociado al registro que se está validando.

                Args:
                    field (str): Nombre del campo inválido del registro actual.
                    message (str): Descripción del problema encontrado.

                Returns:
                    None: No devuelve ningún valor.
                """
                add_error(line_number, name, field, message)

            tower_id = record.get("tower_id")
            if not isinstance(tower_id, str) or not tower_id.strip():
                error("tower_id", "Debe ser un texto no vacío.")
            note = record.get("note", "")
            if not isinstance(note, str):
                error("note", "Debe ser un texto.")

            dimensions = []
            for field in ("width", "height"):
                value = record.get(field)
                if type(value) is not int or value <= 0:
                    error(field, "Debe ser un entero positivo.")
                else:
                    dimensions.append(value)

            image_size = None
            if not isinstance(file_name, str) or not file_name.strip():
                error("file_name", "Debe ser una ruta relativa no vacía.")
            else:
                try:
                    relative = PurePosixPath(file_name)
                    path = (images_dir / relative).resolve()
                    if (
                        relative.is_absolute()
                        or ".." in relative.parts
                        or "\\" in file_name
                        or not path.is_relative_to(images_dir)
                    ):
                        error(
                            "file_name",
                            "La ruta debe permanecer dentro de la raíz de imágenes.",
                        )
                    else:
                        if path in seen_paths:
                            error(
                                "file_name",
                                f"Imagen repetida; aparece en la línea {seen_paths[path]}.",
                            )
                        else:
                            seen_paths[path] = line_number
                        with Image.open(path) as image:
                            image_size = image.size
                            image.load()
                        if len(dimensions) == 2 and tuple(dimensions) != image_size:
                            error(
                                "dimensions",
                                f"Dimensiones declaradas {tuple(dimensions)}; reales {image_size}.",
                            )
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    Image.DecompressionBombError,
                ) as exc:
                    error("file_name", f"No se pudo resolver o leer la imagen: {exc}")

            objects = record.get("objects")
            boxes = objects.get("bbox") if isinstance(objects, dict) else None
            if not isinstance(boxes, list):
                error(
                    "objects.bbox", "Debe ser una lista de cajas [x, y, ancho, alto]."
                )
            else:
                seen_boxes = set()
                # Si no se pudo abrir la imagen, verificar al menos los límites
                # declarados, siempre que ambas dimensiones sean válidas.
                bounds = image_size or (
                    tuple(dimensions) if len(dimensions) == 2 else None
                )
                for index, box in enumerate(boxes):
                    field = f"objects.bbox[{index}]"
                    if (
                        not isinstance(box, list)
                        or len(box) != 4
                        or any(type(v) not in (int, float) for v in box)
                    ):
                        error(
                            field, "Debe contener cuatro números [x, y, ancho, alto]."
                        )
                        continue
                    # Los enteros de Python son finitos incluso si exceden el
                    # rango de float; evitar convertirlos con math.isfinite.
                    if any(isinstance(v, float) and not math.isfinite(v) for v in box):
                        error(field, "Las coordenadas deben ser finitas.")
                        continue
                    x, y, width, height = box
                    if x < 0 or y < 0 or width <= 0 or height <= 0:
                        error(
                            field, "El origen debe ser no negativo y el área positiva."
                        )
                    elif bounds and (x + width > bounds[0] or y + height > bounds[1]):
                        error(
                            field, f"La caja excede los límites de la imagen {bounds}."
                        )
                    if tuple(box) in seen_boxes:
                        error(field, "Caja duplicada en la misma imagen.")
                    seen_boxes.add(tuple(box))

            if len(errors) > previous_errors:
                invalid_records += 1

    if not total_records:
        add_error(None, None, "record", "El archivo no contiene registros.")

    return dict(
        valid=not errors,
        total_records=total_records,
        valid_records=total_records - invalid_records,
        invalid_records=invalid_records,
        errors=errors,
    )
