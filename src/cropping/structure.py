"""Máscaras binarias de estructura; nunca se aplican al RGB del recorte."""

from pathlib import Path

import cv2
import numpy as np


def mask_from_polygons(polygons, image_shape):
    """Convierte los polígonos del segmentador en una máscara binaria de estructura."""
    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        points = np.asarray(polygon, dtype=float).reshape(-1, 2)
        if not np.isfinite(points).all():
            raise ValueError("El polígono contiene coordenadas no finitas.")
        if len(points) >= 3:
            points = np.clip(points, (0, 0), (width - 1, height - 1))
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask


def prepare_mask(mask: np.ndarray | None, image_shape: tuple[int, int]):
    """Acepta una máscara de menor resolución con la misma proporción."""
    if mask is None:
        return None, "missing"
    if mask.ndim != 2 or not mask.size or not np.isfinite(mask).all():
        raise ValueError("La máscara debe ser una matriz 2D finita y no vacía.")
    height, width = image_shape
    if not np.isclose(mask.shape[1] / mask.shape[0], width / height, rtol=0.01):
        raise ValueError("La proporción de la máscara no coincide con la imagen.")
    mask = (mask > 0).astype(np.uint8)
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return (mask, "ok") if mask.any() else (None, "empty")


def filter_small_components(mask: np.ndarray, min_area_px=100) -> np.ndarray:
    """Elimina regiones de menos de min_area_px píxeles, con conectividad 8.

    Devuelve una máscara uint8 de 0/1 sin modificar la entrada. Cero desactiva
    el filtro. El área se mide a la resolución de la máscara recibida.
    """
    if type(min_area_px) is not int or min_area_px < 0:
        raise ValueError("El área mínima debe ser un entero no negativo.")
    if mask.ndim != 2 or not mask.size or not np.isfinite(mask).all():
        raise ValueError("La máscara debe ser una matriz 2D finita y no vacía.")
    binary = (mask > 0).astype(np.uint8)
    if min_area_px <= 1:
        return binary
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area_px
    keep[0] = False  # El fondo nunca es estructura.
    return keep[labels].astype(np.uint8)


def dilate_mask(mask: np.ndarray, radius_px=16) -> np.ndarray:
    if type(radius_px) is not int or radius_px < 0:
        raise ValueError("El margen de la máscara debe ser un entero no negativo.")
    if radius_px == 0:
        return mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1)
    )
    return cv2.dilate(mask, kernel)


def load_structure_mask(image: Path, masks_root: Path | None, tower_id=None):
    """Carga masks/<torre>/<foto.JPG>.png, o <foto>.png en layouts anteriores.

    La ausencia devuelve None. Una máscara existente pero ilegible da error.
    No se buscan coincidencias globales por nombre entre distintas torres.
    """
    if masks_root is None:
        return None
    image, root = Path(image), Path(masks_root)
    parents = []
    if not image.is_absolute():
        parents.append(root / image.parent)
    if tower_id:
        parents.append(root / tower_id)
    parents.extend([root / image.parent.name, root / image.parent.parent.name, root])
    for parent in dict.fromkeys(parents):
        for name in dict.fromkeys([f"{image.name}.png", f"{image.stem}.png"]):
            path = parent / name
            if not path.is_file():
                continue
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"No se pudo leer la máscara: {path}")
            return mask
    return None
