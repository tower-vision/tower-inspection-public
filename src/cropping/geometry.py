"""Ventanas y anotaciones SAHI; coordenadas de borde, sin rotar EXIF."""

from dataclasses import dataclass
from math import nextafter

import cv2
import numpy as np
from sahi.slicing import get_slice_bboxes
from sahi.utils.coco import CocoAnnotation


@dataclass(frozen=True)
class Window:
    x0: int
    y0: int
    width: int
    height: int
    size: int | None = None

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.x0, self.y0)):
            raise ValueError("El origen debe tener coordenadas enteras no negativas.")
        if (
            any(type(v) is not int or v <= 0 for v in (self.width, self.height))
            or self.size is not None
            and (type(self.size) is not int or self.size < max(self.width, self.height))
        ):
            raise ValueError("La región válida debe estar contenida en la ventana.")

    @property
    def pad_right(self) -> int:
        return self.output_width - self.width

    @property
    def pad_bottom(self) -> int:
        return self.output_height - self.height

    @property
    def output_width(self) -> int:
        return self.size or self.width

    @property
    def output_height(self) -> int:
        return self.size or self.height


def make_window(x0: int, y0: int, width: int, height: int, size: int) -> Window:
    if not (0 <= x0 < width and 0 <= y0 < height):
        raise ValueError("El origen de la ventana debe estar dentro de la imagen.")
    return Window(x0, y0, min(size, width - x0), min(size, height - y0), size)


def grid_windows(
    width: int, height: int, window: int | None, stride: int | None
) -> list[Window]:
    """SAHI genera la grilla; window=stride=None activa su selección automática."""
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError("Las dimensiones deben ser enteros positivos.")
    if (window is None) != (stride is None):
        raise ValueError("window y stride deben ser ambos null o enteros positivos.")
    if window is not None and (
        any(type(v) is not int or v <= 0 for v in (window, stride)) or stride > window
    ):
        raise ValueError("window y stride deben ser positivos y stride <= window.")
    # SAHI trunca overlap * window; evita perder un píxel por redondeo flotante.
    overlap = nextafter((window - stride) / window, 1.0) if window is not None else 0.2
    boxes = get_slice_bboxes(
        image_height=height,
        image_width=width,
        slice_height=window,
        slice_width=window,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
    )
    return [Window(x1, y1, x2 - x1, y2 - y1, window) for x1, y1, x2, y2 in boxes]


def cut_window(image: np.ndarray, window: Window) -> np.ndarray:
    """Extrae píxeles originales; rellena solo derecha y abajo con gris 114."""
    crop = image[
        window.y0 : window.y0 + window.height,
        window.x0 : window.x0 + window.width,
    ]
    if crop.shape[:2] != (window.height, window.width):
        raise ValueError("La ventana no corresponde a las dimensiones de la imagen.")
    if window.pad_right or window.pad_bottom:
        crop = cv2.copyMakeBorder(
            crop,
            0,
            window.pad_bottom,
            0,
            window.pad_right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
    return crop


def xywh_to_xyxy(box) -> tuple[float, float, float, float]:
    x, y, width, height = box
    return x, y, x + width, y + height


def transform_box(box, window: Window, min_area_keep=0.5, min_side=4.0):
    """Intersección en coordenadas locales y estado full/truncated/reject.

    None significa que no hay intersección. Incluso reject devuelve el fragmento
    visible: sirve para visualizarlo y para etiquetar TODOS los fragmentos en val.
    La fracción corresponde al área de la caja, no a una máscara del daño.
    """
    x1, y1, x2, y2 = box
    annotation = CocoAnnotation.from_coco_bbox(
        bbox=[x1, y1, x2 - x1, y2 - y1], category_id=0, category_name="coating_loss"
    )
    sliced = annotation.get_sliced_coco_annotation(
        [window.x0, window.y0, window.x0 + window.width, window.y0 + window.height]
    )
    if sliced.area <= 0:
        return None
    left, top, width, height = sliced.bbox
    if sliced.area >= annotation.area - 1e-6:
        status = "full"
    elif (
        sliced.area / annotation.area >= min_area_keep
        and min(width, height) >= min_side
    ):
        status = "truncated"
    else:
        status = "reject"
    return (
        left,
        top,
        left + width,
        top + height,
        status,
    )
