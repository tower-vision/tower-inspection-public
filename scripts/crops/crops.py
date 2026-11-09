r"""Utilidades para recortar fotos según la máscara de estructura SAM3.
Calcula ventanas, padding gris, máscaras unidas y dilatadas, y cajas por recorte.
Sin máscara conserva toda la grilla; process_record escribe imágenes sin etiquetas.

Se importa desde scripts.crops.labels; para generar el dataset del proyecto:
    .venv/bin/python scripts/crops/make_crops.py --config config/crops/crops.yaml

Este módulo no tiene opciones de consola. Ventana, paso y dilatación se configuran
en el YAML que consume make_crops.py.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PAD_VALUE = 114  # Gris neutro, mismo que YOLO letterbox

_MASK_FILES: dict[
    str, list[Path]
] = {}  # masks_root -> todos los PNG que hay debajo (se listan una sola vez)


# Grilla
def grid_origins(length: int, window: int, stride: int) -> list[int]:
    """1D window origins. Last window is anchored to the far border."""
    n = 1 + math.ceil(max(length - window, 0) / stride)
    last = max(length - window, 0)
    origins = sorted({min(i * stride, last) for i in range(n)})
    return origins


def grid_windows(width: int, height: int, window: int = 1024, stride: int = 768):
    """All (x0, y0) window origins. If an image side is < window, origin is 0 (padded later)."""
    xs = grid_origins(width, window, stride)
    ys = grid_origins(height, window, stride)
    return [(x, y) for y in ys for x in xs]


# Máscara de estructura
def resolve_mask_path(
    json_path: Path, mask_name: str, masks_root: Path | None, stem: str
) -> Path:
    """
    Busca el PNG de la máscara. En el dataset hay una máscara por foto: masks_root/<torre>/<foto>.png.
    También prueba otras organizaciones (carpeta por foto con mask_001.png, etc.) y, si no la encuentra,
    busca en todo masks_root un archivo o carpeta con el nombre exacto de la foto.
    """
    tower = json_path.parent.name  # jsons/T04/<foto>.json -> T04
    roots = [json_path.parent] + ([masks_root] if masks_root is not None else [])
    tried: list[Path] = []
    for root in roots:
        for cand in (
            root / tower / f"{stem}.png",
            root / f"{stem}.png",  # una máscara por foto: images/<torre>/<foto>.png
            root / mask_name,
            root / stem / mask_name,
            root / tower / stem / mask_name,
            root / json_path.stem / mask_name,
        ):
            if cand not in tried:
                tried.append(cand)
            if cand.is_file():
                return cand
    n_files = 0
    if masks_root is not None:
        key = str(masks_root)
        if key not in _MASK_FILES:
            _MASK_FILES[key] = [q for q in masks_root.rglob("*.png")]
        n_files = len(_MASK_FILES[key])
        hits = [
            q
            for q in _MASK_FILES[key]
            if (q.name == f"{stem}.png" or q.name.endswith(Path(mask_name).name))
            and (stem in q.parent.parts or q.name.startswith(stem))
        ]
        if hits:
            hits.sort(
                key=lambda q: (tower not in q.parts, len(q.parts))
            )  # prefiere la misma torre y la ruta más corta
            return hits[0]
    raise FileNotFoundError(
        f"mask {mask_name!r} for photo {stem!r} not found ({n_files} png files under masks_root); "
        f"first tried: " + ", ".join(map(str, tried[:3]))
    )


def load_structure_mask(
    record: dict, json_path: Path, masks_root: Path | None
) -> np.ndarray | None:
    """
    Por cada detección del JSON abre el PNG de la máscara, que está en masks_root (para encontrarlo usa resolve_mask_path()).
    Si la máscara tiene otro tamaño, la escala al tamaño de la foto (ancho × alto del JSON) sin suavizar. Después une todas las
    detecciones en una sola máscara (blanco = metal). Si queda vacía, devuelve None.
    """
    W, H = int(record["width"]), int(record["height"])
    stem = Path(record["image"]).stem
    union = np.zeros((H, W), np.uint8)
    for det in record.get("detections", []):
        m = cv2.imread(
            str(resolve_mask_path(json_path, det["mask"], masks_root, stem)),
            cv2.IMREAD_GRAYSCALE,
        )
        if m is None:
            raise ValueError(f"cannot read mask {det['mask']}")
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        union |= (m > 127).astype(np.uint8) * 255
    return union if union.any() else None


def dilate_mask(mask: np.ndarray, radius_px: int = 16) -> np.ndarray:
    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1)
    )
    return cv2.dilate(mask, k)


# Recortes
@dataclass
class Window:
    x0: int
    y0: int
    pad_right: int  # Pixels de padding agregados a la derecha
    pad_bottom: int
    mask_fraction: float  # Fracción de la ventana que toca la estructura (0.0 a 1.0)


def select_windows(
    width: int,
    height: int,
    mask: np.ndarray | None,
    window: int = 1024,
    stride: int = 768,
    dilate_px: int = 16,
) -> tuple[list[Window], str]:
    """
    grid_windows() y grid_origins() calculan dónde empieza cada ventana.
    Con paso 768 sale 0, 768, 1536, 2304, 3072 en horizontal, y de forma similar en vertical. En total salen 20 posiciones.

    dilate_mask() agranda la máscara 16 px.

    Para cada ventana, select_windows() mira si la máscara agrandada tiene algún píxel blanco adentro. Si lo tiene, la conserva.
    Si no, la descarta. Si no hay máscara, las conserva todas.
    Devuelve la lista de ventanas y un estado: "ok" si había máscara, "no_mask" si no.
    """
    origins = grid_windows(width, height, window, stride)
    dil = dilate_mask(mask, dilate_px) if mask is not None else None
    out: list[Window] = []
    for x0, y0 in origins:
        x1, y1 = min(x0 + window, width), min(y0 + window, height)
        frac = 0.0
        if dil is not None:
            if not dil[y0:y1, x0:x1].any():
                continue  # Conserva cualquiera que toque la estructura dilatada
            frac = float((mask[y0:y1, x0:x1] > 0).mean())
        out.append(Window(x0, y0, window - (x1 - x0), window - (y1 - y0), frac))
    return out, ("ok" if dil is not None else "no_mask")


def cut_window(img: np.ndarray, w: Window, window: int = 1024) -> np.ndarray:
    """
    Corta los 1024×1024 píxeles de la foto original. Si la ventana se sale de la foto, rellena con gris.
    """
    crop = img[w.y0 : w.y0 + window, w.x0 : w.x0 + window]
    if w.pad_right or w.pad_bottom:
        crop = cv2.copyMakeBorder(
            crop,
            0,
            w.pad_bottom,
            0,
            w.pad_right,
            cv2.BORDER_CONSTANT,
            value=(PAD_VALUE,) * 3,
        )
    return crop


def transform_box(
    box_xyxy,
    w: Window,
    window: int = 1024,
    min_area_keep: float = 0.70,
    min_side: float = 4.0,
):
    """Original-image box -> crop pixel box, or None if it must not be used as a label.

    Returns (x1, y1, x2, y2, status) with status 'full' or 'truncated'. None means the box
    is outside the crop; 'reject' means it is partially inside but fails the keep rule
    (caller must DROP THE WINDOW from train, never treat the fragment as background).
    """
    bx1, by1, bx2, by2 = box_xyxy
    area = max(bx2 - bx1, 0) * max(by2 - by1, 0)
    ix1, iy1 = max(bx1, w.x0), max(by1, w.y0)
    ix2, iy2 = (
        min(bx2, w.x0 + window - w.pad_right),
        min(by2, w.y0 + window - w.pad_bottom),
    )
    if ix2 <= ix1 or iy2 <= iy1 or area <= 0:
        return None
    inter = (ix2 - ix1) * (iy2 - iy1)
    out = (ix1 - w.x0, iy1 - w.y0, ix2 - w.x0, iy2 - w.y0)
    if inter >= area - 1e-6:
        return (*out, "full")
    if inter / area >= min_area_keep and min(ix2 - ix1, iy2 - iy1) >= min_side:
        return (*out, "truncated")
    return (0, 0, 0, 0, "reject")


def process_record(
    json_path: Path,
    images_root: Path,
    masks_root: Path | None,
    out_images: Path,
    tower_split: dict[str, str],
    window: int = 1024,
    stride: int = 768,
    dilate_px: int = 16,
    jpeg_quality: int = 95,
) -> list[dict]:
    rec = json.loads(json_path.read_text(encoding="utf-8"))
    rel = Path(rec["image"])
    tower = rel.parts[0]
    split = tower_split.get(tower) or "unassigned"
    img_path = images_root / rel
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(img_path)
    H, W = img.shape[:2]
    if (W, H) != (rec["width"], rec["height"]):
        raise ValueError(
            f"{rel}: image is {W}x{H} but json says {rec['width']}x{rec['height']}"
        )
    mask = load_structure_mask(rec, json_path, masks_root)
    windows, status = select_windows(W, H, mask, window, stride, dilate_px)
    rows = []
    dest = out_images / split
    dest.mkdir(parents=True, exist_ok=True)
    for w in windows:
        crop_id = f"{tower}_{rel.stem}_x{w.x0}_y{w.y0}"
        cv2.imwrite(
            str(dest / f"{crop_id}.jpg"),
            cut_window(img, w, window),
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
        rows.append(
            dict(
                crop_id=crop_id,
                parent_image=str(rel).replace("\\", "/"),
                tower_id=tower,
                split=split,
                x0=w.x0,
                y0=w.y0,
                crop_size=window,
                pad_right=w.pad_right,
                pad_bottom=w.pad_bottom,
                parent_w=W,
                parent_h=H,
                mask_status=status,
                mask_fraction=round(w.mask_fraction, 4),
                needs_human_review=bool(
                    rec.get("cleanup", {}).get("needs_human_review", False)
                ),
            )
        )
    return rows
