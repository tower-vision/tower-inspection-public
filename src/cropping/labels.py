"""Anotaciones revisadas y política de entrenamiento, fuera del selector general."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from .geometry import Window, make_window, transform_box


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


def load_annotations(path: Path, review_path: Path | None = None) -> dict[str, dict]:
    """Une inventario y revisión por identidad; no presume revisada una foto sin estado."""
    records = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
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
        if name in records:
            raise ValueError(f"Imagen duplicada en el inventario: {name}")
        if not record.get("tower_id") or relative.parts[0] != record["tower_id"]:
            raise ValueError(f"La ruta y tower_id no coinciden: {name}")
        if any(
            type(record.get(k)) is not int or record[k] <= 0
            for k in ("width", "height")
        ):
            raise ValueError(f"Dimensiones inválidas: {name}")
        objects = record.get("objects")
        if not isinstance(objects, dict) or not isinstance(objects.get("bbox"), list):
            raise ValueError(f"objects.bbox debe ser una lista: {name}")
        boxes = np.asarray(objects["bbox"], dtype=float)
        if len(objects["bbox"]):
            if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
                raise ValueError(f"Cajas inválidas: {name}")
            xy, wh = boxes[:, :2], boxes[:, 2:]
            if (
                (xy < 0).any()
                or (wh <= 0).any()
                or (xy + wh > [record["width"], record["height"]]).any()
            ):
                raise ValueError(f"Cajas fuera de la imagen o vacías: {name}")
        if review_path is not None:
            for field in ("status", "reviewer", "note"):
                record.pop(field, None)
        record.setdefault("status", "pending")
        records[name] = record
    if review_path is not None:
        review = json.loads(Path(review_path).read_text(encoding="utf-8"))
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
            record.update(
                {k: row[k] for k in ("status", "reviewer", "note") if k in row}
            )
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
    """YOLO normalizado. En validación se etiquetan todos los fragmentos visibles."""
    lines, full, truncated, rejected = [], 0, 0, 0
    for box in boxes:
        result = transform_box(box, window, min_area_keep, min_side)
        if result is None:
            continue
        x1, y1, x2, y2, status = result
        full += status == "full"
        truncated += status == "truncated"
        rejected += status == "reject"
        if status == "reject" and not include_partial:
            continue
        size = window.size
        lines.append(
            f"0 {(x1 + x2) / 2 / size:.8f} {(y1 + y2) / 2 / size:.8f} "
            f"{(x2 - x1) / size:.8f} {(y2 - y1) / size:.8f}"
        )
    return lines, full, truncated, rejected


def covered_boxes(boxes, windows, config: TrainingCropConfig) -> list[bool]:
    return [
        any(
            (result := transform_box(box, w, config.min_area_keep, config.min_side))
            is not None
            and result[4] != "reject"
            for w in windows
        )
        for box in boxes
    ]


def extra_windows_for_uncovered(
    boxes, windows, width, height, size, config: TrainingCropConfig
) -> list[Window]:
    """Solo train: busca 3 × 3 posiciones por caja, sin búsqueda exhaustiva.

    Prueba centrado y extremos que contienen la caja. Evita ventanas que dejan
    fragmentos sin etiqueta. Si ninguna sirve, informa la falta de cobertura.
    """
    kept = [
        w
        for w in windows
        if window_labels(boxes, w, config.min_area_keep, config.min_side)[3] == 0
    ]
    extra = []

    def origins(start, end, limit):
        low, high = max(0, math.ceil(end - size)), min(math.floor(start), limit)
        return sorted({low, high, (low + high) // 2}) if high >= low else []

    for box in boxes:
        if covered_boxes([box], kept + extra, config)[0]:
            continue
        x1, y1, x2, y2 = box
        best, best_count = None, -1
        for y in origins(y1, y2, max(height - size, 0)):
            for x in origins(x1, x2, max(width - size, 0)):
                w = make_window(x, y, width, height, size)
                _, nf, _, nr = window_labels(
                    boxes, w, config.min_area_keep, config.min_side
                )
                if nr == 0 and nf > best_count:
                    best, best_count = w, nf
        if best is not None:
            extra.append(best)
    return extra


def training_candidates(
    boxes, plan, image_shape, config: TrainingCropConfig, identity: str
):
    """Devuelve ventanas, etiquetas y descartes; nunca altera la política de val/test."""
    height, width = image_shape
    size = plan.windows[0].size
    extra = (
        extra_windows_for_uncovered(boxes, plan.windows, width, height, size, config)
        if config.add_cover_windows
        else []
    )
    candidates = []
    for w in plan.windows + extra:
        lines, _, _, nr = window_labels(boxes, w, config.min_area_keep, config.min_side)
        candidates.append(
            dict(
                window=w, lines=lines, drop_reason="partial_box_rejected" if nr else ""
            )
        )
    n_pos = sum(bool(c["lines"]) and not c["drop_reason"] for c in candidates)
    negatives = [c for c in candidates if not c["drop_reason"] and not c["lines"]]
    quota = math.ceil(config.neg_per_pos * n_pos) if n_pos else config.neg_min_empty
    if len(negatives) > quota:
        chosen = random.Random(f"{config.seed}-{identity}").sample(
            range(len(negatives)), quota
        )
        for index, candidate in enumerate(negatives):
            if index not in chosen:
                candidate["drop_reason"] = "negative_subsampled"
    return candidates
