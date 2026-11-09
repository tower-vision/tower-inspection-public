r"""Combina cajas revisadas y máscaras SAM3 para etiquetar recortes de coating_loss.
Lee cajas [x, y, ancho, alto] en píxeles y el estado separado de revisión.
Solo reviewed con cajas vacías cuenta como negativo confirmado.

Se usa desde el comando principal; este módulo no tiene opciones de consola:
    .venv/bin/python scripts/crops/make_crops.py --config config/crops/crops.yaml

El YAML controla escala, cobertura de cajas y muestreo de negativos de train.
Las fotos se buscan en images_root/<torre>/zoom/. Escribe JPEG, TXT YOLO y
devuelve registros de trazabilidad al script principal.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import replace
from pathlib import Path

import cv2

from .crops import (Window, cut_window, load_structure_mask, select_windows, transform_box)


def load_annotations(path: Path, review_path: Path | None = None) -> dict[str, dict]:
    """Load model labels and, when requested, the separate review context."""
    out: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["file_name"]] = r
    if review_path is not None:
        review = json.loads(Path(review_path).read_text(encoding="utf-8"))
        if review.get("version") != 1 or not isinstance(review.get("records"), list):
            raise ValueError("El archivo de revisión no tiene un formato válido.")
        for row in review["records"]:
            record = out.get(row["file_name"])
            if record is not None and record["tower_id"] == row["tower_id"]:
                for field in ("status", "reviewer", "note"):
                    record.pop(field, None)
                    if field in row:
                        record[field] = row[field]
        for record in out.values():
            record.setdefault("status", "pending")
    return out


def xywh_to_xyxy(b):
    x, y, w, h = b
    return (x, y, x + w, y + h)


def _fits(b, w: Window, window: int) -> bool:
    x1, y1, x2, y2 = b
    return x1 >= w.x0 and y1 >= w.y0 and x2 <= w.x0 + window - w.pad_right and y2 <= w.y0 + window - w.pad_bottom


def _covered(b, w: Window, window: int, min_area_keep: float, min_side: float) -> bool:
    t = transform_box(b, w, window, min_area_keep, min_side)
    return t is not None and t[4] in ("full", "truncated")


def extra_windows_for_uncovered(boxes, windows: list[Window], W: int, H: int, window: int,
                                min_area_keep: float = 0.50, min_side: float = 4.0, step: int = 64):
    """
    Solo para train.

    Una caja queda "cubierta" si alguna ventana que se va a conservar (la grilla sin cajas cortadas) la contiene
    completa o truncada de forma válida. Para cada caja que NO está cubierta, se DESPLAZA una ventana de 1024
    (en pasos de `step` px) buscando una posición que contenga la caja completa y no corte ninguna otra caja.
    Entre las posiciones válidas se elige la que contiene más cajas completas. Esa ventana se agrega y ayuda a
    cubrir otras cajas cercanas. Si no existe ninguna posición válida (caja más grande que la ventana, o rodeada
    de cajas que cualquier ventana cortaría), la caja se deja sin cubrir y se informa en la métrica de cobertura.
    Esta es la única parte que usa las cajas reales para elegir recortes, y por eso solo corre en train.
    """
    kept = [w for w in windows if window_labels(boxes, w, window, min_area_keep, min_side)[3] == 0]
    extra: list[Window] = []
    xmax, ymax = max(W - window, 0), max(H - window, 0)

    def candidates(lo, hi, top):  # posiciones de la esquina de la ventana en un eje
        lo, hi = max(lo, 0), min(hi, top)
        if hi < lo:
            return []
        return sorted({*range(int(lo), int(hi) + 1, step), int(lo), int(hi)})

    for b in boxes:
        if any(_covered(b, w, window, min_area_keep, min_side) for w in kept + extra):
            continue
        if (b[2] - b[0]) > window or (b[3] - b[1]) > window:
            continue
        best = None
        for y0 in candidates(b[3] - window, b[1], ymax):
            for x0 in candidates(b[2] - window, b[0], xmax):
                w = Window(x0, y0, max(window - (W - x0), 0), max(window - (H - y0), 0), 0.0)
                if not _fits(b, w, window):
                    continue
                _, nf, _, nr = window_labels(boxes, w, window, min_area_keep, min_side)
                if nr == 0 and (best is None or nf > best[0]):
                    best = (nf, w)
        if best:
            extra.append(best[1])
    return extra


def window_labels(boxes, w: Window, window: int, min_area_keep: float, min_side: float):
    """
    Revisa cada caja con transform_box() (en crops.py), que calcula cuánto de la caja entra en la ventana:
    Entra completa: la convierte a coordenadas del recorte.
    Entra cortada pero ≥70 % del área y ≥4 px: la acepta como truncada.
    Entra cortada y no cumple: la rechaza.
    No entra: la ignora.
    Devuelve (líneas, n_full, n_truncated, n_rejected) donde líneas es la lista de etiquetas YOLO para la ventana.
    """
    lines, nf, nt, nr = [], 0, 0, 0
    for b in boxes:
        t = transform_box(b, w, window, min_area_keep, min_side)
        if t is None:
            continue
        x1, y1, x2, y2, st = t
        if st == "reject":
            nr += 1
            continue
        nf += st == "full"
        nt += st == "truncated"
        lines.append(f"0 {(x1 + x2) / 2 / window:.6f} {(y1 + y2) / 2 / window:.6f} {(x2 - x1) / window:.6f} {(y2 - y1) / window:.6f}")
    return lines, nf, nt, nr


def process_record_with_labels(
    json_path: Path, ann_by_image: dict[str, dict], images_root: Path, masks_root: Path | None,
    out_dir: Path, tower_split: dict[str, str], window=1024, stride=768, dilate_px=16,
    jpeg_quality=95, min_area_keep=0.70, min_side=4.0, add_cover_windows=True,
    min_neg_mask_fraction=0.02, neg_per_pos=0.5, neg_min_empty=2, seed=0,
    target_width=None, rescale_above=6000,
):
    """
    Lee el JSON de SAM3 y busca en el diccionario las cajas de esa foto. Si no hay registro, o su estado no es reviewed, la saltea.
    Decide la partición mirando la torre (T01 → train).
    Abre la foto original con OpenCV (está en images_root/<torre>/zoom/) y verifica que mida lo mismo que dicen las anotaciones. Si no coincide, da error.
    Convierte las cajas con xywh_to_xyxy(), de [x, y, w, h] a [x1, y1, x2, y2].
    Carga la máscara de la torre.
    Normaliza la escala: si la foto es más ancha que rescale_above px (8064x6048, 8192x6144) la reduce a target_width de ancho
    (foto, cajas y máscara con el mismo factor), para que el daño tenga un tamaño parecido en todas las fotos.
    Las coordenadas x0, y0 de los recortes quedan en la escala de la foto reducida (columna scale de crops.csv).
    Elige las ventanas. En train, a las de la grilla se suman ventanas DESPLAZADAS para las cajas que quedarían sin cubrir.
    Calcula las etiquetas de cada ventana y, solo en train, decide cuáles se conservan:
      - las ventanas con cajas (positivas) se conservan siempre;
      - las ventanas negativas (sin cajas) se descartan si la estructura cubre menos de min_neg_mask_fraction
        de la ventana ("negative_low_mask"), y de las que quedan se conserva como máximo
        ceil(neg_per_pos × positivas) por foto, al azar con semilla fija ("negative_subsampled");
        si la foto no tiene positivas, hasta neg_min_empty negativas;
      - las ventanas con una caja cortada que no cumple la regla se descartan ("partial_box_rejected").
    En val y test se conserva toda la grilla.
    Corta cada ventana conservada y escribe imagen y etiqueta.

    Returns (rows, skip_reason). skip_reason is None when crops were produced.
    """
    rec = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rel = str(rec["image"]).replace("\\", "/")
    ann = ann_by_image.get(rel)
    if ann is None:
        return [], "no_annotation_record"
    if ann.get("status") != "reviewed":
        return [], "annotation_not_reviewed"
    tower = ann["tower_id"]
    split = tower_split.get(tower) or "unassigned"
    img_path = images_root / tower / "zoom" / Path(rel).name  # las fotos están en data/raw/<torre>/zoom/
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:  # foto no descargada o ilegible: se saltea y queda en skipped.csv
        return [], "image_not_found"
    H, W = img.shape[:2]
    if (W, H) != (ann["width"], ann["height"]) or (W, H) != (rec["width"], rec["height"]):
        raise ValueError(f"{rel}: size mismatch image={W}x{H} ann={ann['width']}x{ann['height']} sam={rec['width']}x{rec['height']}")
    boxes = [xywh_to_xyxy(b) for b in ann["objects"]["bbox"]]
    if any(b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H or b[2] <= b[0] or b[3] <= b[1] for b in boxes):
        raise ValueError(f"{rel}: box outside image or non-positive size")

    mask = load_structure_mask(rec, Path(json_path), masks_root)
    scale = 1.0
    if target_width and W > rescale_above:  # normalizar la escala de las fotos muy grandes
        scale = target_width / W
        W, H = round(W * scale), round(H * scale)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        boxes = [(b[0] * scale, b[1] * scale, min(b[2] * scale, W), min(b[3] * scale, H)) for b in boxes]
        if mask is not None:
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    windows, mask_status = select_windows(W, H, mask, window, stride, dilate_px)  # boxes NOT used here
    n_cover = 0
    if split == "train" and add_cover_windows:  # only train may use real boxes to choose crops
        extra = extra_windows_for_uncovered(boxes, windows, W, H, window, min_area_keep, min_side)
        if mask is not None:  # las ventanas desplazadas se crean sin mirar la máscara: calcular su fracción real
            extra = [replace(w, mask_fraction=float((mask[w.y0:w.y0 + window, w.x0:w.x0 + window] > 0).mean())) for w in extra]
        n_cover, windows = len(extra), windows + extra

    # Pasada 1: etiquetas de todas las ventanas
    cand = []
    for i, w in enumerate(windows):
        lines, nf, nt, nr = window_labels(boxes, w, window, min_area_keep, min_side)
        cand.append(dict(w=w, lines=lines, nf=nf, nt=nt, nr=nr, cover=i >= len(windows) - n_cover, drop=""))

    # Pasada 2: decidir qué ventanas se conservan (solo train)
    if split == "train":
        for c in cand:
            if c["nr"] > 0:  # nunca convertir una caja parcial en fondo: se descarta la ventana
                c["drop"] = "partial_box_rejected"
        n_pos = sum(1 for c in cand if not c["drop"] and c["lines"])
        negs = [c for c in cand if not c["drop"] and not c["lines"]]
        if mask_status == "ok":  # sin máscara la fracción no se conoce: solo se submuestrea
            for c in negs:
                if c["w"].mask_fraction < min_neg_mask_fraction:
                    c["drop"] = "negative_low_mask"
        eligible = [c for c in negs if not c["drop"]]
        quota = math.ceil(neg_per_pos * n_pos) if n_pos else neg_min_empty
        if len(eligible) > quota:
            chosen = {id(c) for c in random.Random(f"{seed}-{rel}").sample(eligible, quota)}
            for c in eligible:
                if id(c) not in chosen:
                    c["drop"] = "negative_subsampled"

    # Pasada 3: escribir lo que se conserva y registrar todo
    (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    # Cobertura: cuántas cajas de la foto quedan completas o truncadas válidas en algún recorte CONSERVADO
    kept_w = [c["w"] for c in cand if not c["drop"]]
    n_cov = sum(any(_covered(b, w, window, min_area_keep, min_side) for w in kept_w) for b in boxes)
    rows = []
    for c in cand:
        w = c["w"]
        crop_id = f"{tower}_{Path(rel).stem}_x{w.x0}_y{w.y0}"
        if not c["drop"]:
            cv2.imwrite(str(out_dir / "images" / split / f"{crop_id}.jpg"), cut_window(img, w, window),
                        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            (out_dir / "labels" / split / f"{crop_id}.txt").write_text(
                "\n".join(c["lines"]) + ("\n" if c["lines"] else ""), encoding="utf-8")
        rows.append(dict(crop_id=crop_id, parent_image=rel, tower_id=tower, split=split, x0=w.x0, y0=w.y0,
                         kept=not c["drop"], drop_reason=c["drop"], n_boxes=len(c["lines"]), n_full=c["nf"],
                         n_truncated=c["nt"], n_rejected=c["nr"], cover_window=c["cover"],
                         mask_fraction=round(w.mask_fraction, 4), mask_status=mask_status,
                         reviewer=ann.get("reviewer", ""),
                         photo_boxes=len(boxes), photo_boxes_covered=n_cov, scale=round(scale, 4)))
    return rows, None
