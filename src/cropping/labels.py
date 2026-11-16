"""Carga de anotaciones y reglas de etiquetas para los recortes de entrenamiento."""

import json
import math
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path, PurePosixPath

import numpy as np

from .geometry import Window, transform_box

REVIEW_FIELDS = ("status", "reviewer", "note")


@dataclass(frozen=True)
class TrainingCropConfig:
    min_area_keep: float = 0.5
    min_side: float = 4.0
    add_cover_windows: bool = True
    neg_per_pos: float = 0.5
    neg_min_empty: int = 2
    seed: int = 0

    def __post_init__(self):
        if not np.isfinite(self.min_area_keep) or not 0 < self.min_area_keep <= 1:
            raise ValueError("min_area_keep debe estar en (0, 1].")
        if not np.isfinite(self.min_side) or self.min_side <= 0:
            raise ValueError("min_side debe ser positivo.")
        if not np.isfinite(self.neg_per_pos) or self.neg_per_pos < 0:
            raise ValueError("neg_per_pos debe ser no negativo.")
        if type(self.neg_min_empty) is not int or self.neg_min_empty < 0:
            raise ValueError("neg_min_empty debe ser un entero no negativo.")
        if type(self.seed) is not int or type(self.add_cover_windows) is not bool:
            raise ValueError("seed debe ser entero y add_cover_windows booleano.")


def _validate_record(record, known_names):
    """Valida identidad, dimensiones y cajas; devuelve la ruta relativa."""
    if not isinstance(record, dict) or not isinstance(record.get("file_name"), str):
        raise ValueError("Cada registro debe contener un file_name de texto.")
    name = record["file_name"]
    relative = PurePosixPath(name)
    if (
        not relative.parts
        or relative.as_posix() != name
        or relative.is_absolute()
        or ".." in relative.parts
        or "\\" in name
    ):
        raise ValueError(f"Ruta de imagen inválida: {name}")
    if name in known_names:
        raise ValueError(f"Imagen duplicada en el inventario: {name}")
    if not record.get("tower_id") or relative.parts[0] != record["tower_id"]:
        raise ValueError(f"La ruta y tower_id no coinciden: {name}")
    dimensions = [record.get(key) for key in ("width", "height")]
    if any(type(value) is not int or value <= 0 for value in dimensions):
        raise ValueError(f"Dimensiones inválidas: {name}")
    objects = record.get("objects")
    if not isinstance(objects, dict) or not isinstance(objects.get("bbox"), list):
        raise ValueError(f"objects.bbox debe ser una lista: {name}")
    if not objects["bbox"]:
        return name
    boxes = np.asarray(objects["bbox"], dtype=float)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
        raise ValueError(f"Cajas inválidas: {name}")
    xy, wh = boxes[:, :2], boxes[:, 2:]
    if (xy < 0).any() or (wh <= 0).any() or (xy + wh > dimensions).any():
        raise ValueError(f"Cajas fuera de la imagen o vacías: {name}")
    return name


def _apply_review(records, path):
    """Aplica la revisión por nombre y comprueba duplicados y torre."""
    review = json.loads(Path(path).read_text(encoding="utf-8"))
    if review.get("version") != 1 or not isinstance(review.get("records"), list):
        raise ValueError("Formato de revisión inválido.")
    seen = set()
    for row in review["records"]:
        name = row["file_name"]
        if name in seen:
            raise ValueError(f"Revisión duplicada: {name}")
        seen.add(name)
        if name not in records:
            continue
        record = records[name]
        if row["tower_id"] != record["tower_id"]:
            raise ValueError(f"La torre de la revisión no coincide: {name}")
        record.update({key: row[key] for key in REVIEW_FIELDS if key in row})


def load_annotations(path: Path, review_path: Path | None = None) -> dict[str, dict]:
    """Carga el inventario ya revisado; permite aplicar una revisión externa explícita."""
    records = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            name = _validate_record(record, records)
            if review_path is not None:
                for field in REVIEW_FIELDS:
                    record.pop(field, None)
            record.setdefault(
                "status", "pending" if review_path is not None else "reviewed"
            )
            records[name] = record
    if review_path is not None:
        _apply_review(records, review_path)
    return records


def select_records(annotations: dict[str, dict], split_towers: dict[str, list[str]]):
    """Filtra revisión, torre y duplicados derivados antes de generar recortes."""
    if set(split_towers) != {"train", "val", "test"}:
        raise ValueError("El reparto debe tener train, val y test.")
    tower_split = {}
    for split, towers in split_towers.items():
        for tower in towers:
            if tower in tower_split:
                raise ValueError(f"Torre repetida entre particiones: {tower}")
            tower_split[tower] = split
    reviewed = {
        (r["tower_id"], Path(name).stem)
        for name, r in annotations.items()
        if r["status"] == "reviewed" and not Path(name).name.startswith("camera_crop__")
    }
    selected, skipped = [], []
    for name, record in sorted(annotations.items()):
        reason = ""
        parts = Path(name).stem.split("__")
        if record["tower_id"] not in tower_split:
            reason = "tower_excluded"
        elif record["status"] != "reviewed":
            reason = "annotation_not_reviewed"
        elif (
            len(parts) >= 3
            and parts[0] == "camera_crop"
            and (record["tower_id"], parts[1]) in reviewed
        ):
            reason = "reviewed_parent"
        if reason:
            skipped.append({"file_name": name, "reason": reason})
        else:
            selected.append({**record, "split": tower_split[record["tower_id"]]})
    return selected, skipped


def window_labels(
    boxes, window: Window, min_area_keep=0.5, min_side=4.0, include_partial=False
):
    """Devuelve etiquetas YOLO y cantidades de cajas completas, truncadas y rechazadas."""
    lines = []
    counts = {"full": 0, "truncated": 0, "reject": 0}
    width, height = window.output_width, window.output_height
    for box in boxes:
        result = transform_box(box, window, min_area_keep, min_side)
        if result is None:
            continue
        x1, y1, x2, y2, status = result
        counts[status] += 1
        if status == "reject" and not include_partial:
            continue
        lines.append(
            f"0 {(x1 + x2) / 2 / width:.8f} {(y1 + y2) / 2 / height:.8f} "
            f"{(x2 - x1) / width:.8f} {(y2 - y1) / height:.8f}"
        )
    return lines, counts["full"], counts["truncated"], counts["reject"]


def _is_covered(box, windows, config):
    """Indica si alguna ventana conserva una parte suficiente de la caja."""
    for window in windows:
        result = transform_box(box, window, config.min_area_keep, config.min_side)
        if result is not None and result[4] != "reject":
            return True
    return False


def _cover_origins(start, end, length, image_length):
    """Devuelve los extremos y el centro de las posiciones que contienen la caja."""
    low = max(0, math.ceil(end - length))
    high = min(math.floor(start), max(image_length - length, 0))
    return sorted({low, high, (low + high) // 2}) if low <= high else []


def extra_windows_for_uncovered(
    boxes, windows, width, height, size, config: TrainingCropConfig
) -> list[Window]:
    """Agrega ventanas de entrenamiento para cubrir cajas sin dejar fragmentos omitidos."""
    available = [
        window
        for window in windows
        if not window_labels(boxes, window, config.min_area_keep, config.min_side)[3]
    ]
    tile_width, tile_height = (size, size) if isinstance(size, int) else size
    padding = size if isinstance(size, int) else None
    extra = []
    for box in boxes:
        if _is_covered(box, available, config):
            continue
        x1, y1, x2, y2 = box
        positions = product(
            _cover_origins(y1, y2, tile_height, height),
            _cover_origins(x1, x2, tile_width, width),
        )
        candidates = []
        for y, x in positions:
            window = Window(
                x, y, min(tile_width, width - x), min(tile_height, height - y), padding
            )
            _, full, _, rejected = window_labels(
                boxes, window, config.min_area_keep, config.min_side
            )
            if not rejected:
                candidates.append((full, window))
        if candidates:
            _, best = max(candidates, key=lambda candidate: candidate[0])
            extra.append(best)
            available.append(best)
    return extra


def training_candidates(
    boxes, plan, image_shape, config: TrainingCropConfig, identity: str
):
    """Prepara ventanas y etiquetas, marca fragmentos rechazados y muestrea negativos."""
    windows = list(plan.windows)
    if config.add_cover_windows and windows:
        height, width = image_shape
        first = windows[0]
        size = first.size or (first.width, first.height)
        windows += extra_windows_for_uncovered(
            boxes, windows, width, height, size, config
        )
    candidates = []
    for window in windows:
        lines, _, _, rejected = window_labels(
            boxes, window, config.min_area_keep, config.min_side
        )
        candidates.append(
            {
                "window": window,
                "lines": lines,
                "drop_reason": "partial_box_rejected" if rejected else "",
            }
        )
    valid = [candidate for candidate in candidates if not candidate["drop_reason"]]
    negatives = [candidate for candidate in valid if not candidate["lines"]]
    positives = len(valid) - len(negatives)
    quota = (
        math.ceil(config.neg_per_pos * positives) if positives else config.neg_min_empty
    )
    if len(negatives) <= quota:
        return candidates
    chosen = set(
        random.Random(f"{config.seed}-{identity}").sample(range(len(negatives)), quota)
    )
    for index, candidate in enumerate(negatives):
        if index not in chosen:
            candidate["drop_reason"] = "negative_subsampled"
    return candidates
