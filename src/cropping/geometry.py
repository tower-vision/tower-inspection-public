"""Geometría de ventanas y cajas xyxy; coordenadas de borde, sin rotar EXIF."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Window:
    x0: int
    y0: int
    width: int
    height: int
    size: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.x0, self.y0)):
            raise ValueError("El origen debe tener coordenadas enteras no negativas.")
        if (
            any(
                type(v) is not int or v <= 0
                for v in (self.width, self.height, self.size)
            )
            or max(self.width, self.height) > self.size
        ):
            raise ValueError("La región válida debe estar contenida en la ventana.")

    @property
    def pad_right(self) -> int:
        return self.size - self.width

    @property
    def pad_bottom(self) -> int:
        return self.size - self.height


def grid_origins(length: int, window: int, stride: int) -> list[int]:
    """Cubre un eje completo, anclando la última ventana al borde."""
    if any(type(v) is not int or v <= 0 for v in (length, window, stride)):
        raise ValueError("Dimensión, ventana y paso deben ser enteros positivos.")
    if stride > window:
        raise ValueError("El paso no puede superar la ventana: dejaría huecos.")
    last = max(length - window, 0)
    return sorted({min(i * stride, last) for i in range(math.ceil(last / stride) + 1)})


def make_window(x0: int, y0: int, width: int, height: int, size: int) -> Window:
    if not (0 <= x0 < width and 0 <= y0 < height):
        raise ValueError("El origen de la ventana debe estar dentro de la imagen.")
    return Window(x0, y0, min(size, width - x0), min(size, height - y0), size)


def grid_windows(width: int, height: int, window: int, stride: int) -> list[Window]:
    return [
        make_window(x, y, width, height, window)
        for y in grid_origins(height, window, stride)
        for x in grid_origins(width, window, stride)
    ]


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
    left, top = max(x1, window.x0), max(y1, window.y0)
    right = min(x2, window.x0 + window.width)
    bottom = min(y2, window.y0 + window.height)
    if right <= left or bottom <= top:
        return None
    area = (x2 - x1) * (y2 - y1)
    intersection = (right - left) * (bottom - top)
    if intersection >= area - 1e-6:
        status = "full"
    elif (
        intersection / area >= min_area_keep
        and min(right - left, bottom - top) >= min_side
    ):
        status = "truncated"
    else:
        status = "reject"
    return (
        left - window.x0,
        top - window.y0,
        right - window.x0,
        bottom - window.y0,
        status,
    )
