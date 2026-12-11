"""Intrínsecos aproximados a partir de los metadatos EXIF y XMP de fotos DJI."""

import re
from pathlib import Path
from typing import Any

from PIL import Image

EXIF_IFD = 0x8769
TAG_MODEL = 0x0110
TAG_FOCAL_35MM = 0xA405
TAG_DIGITAL_ZOOM = 0xA404
# Ancho del cuadro de 35 mm: f_px = f35 * zoom * ancho_px / 36.
FILM_WIDTH_MM = 36.0
XMP_PATTERN = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)
PROJECTION_PATTERN = re.compile(r'GPano:ProjectionType="([^"]*)"')


def read_projection(path: Path) -> str | None:
    """
    Lee la proyección declarada en el XMP (GPano:ProjectionType), si existe.

    Args:
        path (Path): Foto JPEG original.

    Returns:
        str | None: Proyección en minúsculas, por ejemplo equirectangular, o None.
    """
    with Path(path).open("rb") as stream:
        match = XMP_PATTERN.search(stream.read(1 << 20))
    if match is None:
        return None
    found = PROJECTION_PATTERN.search(match.group(0).decode("utf-8", "ignore"))
    return found.group(1).lower() if found else None


def skip_equirectangular(path: Path) -> str | None:
    """
    Indica si una foto es un panorama equirectangular, que no sigue el modelo pinhole.

    Args:
        path (Path): Foto original.

    Returns:
        str | None: Motivo de exclusión o None si la foto se conserva.
    """
    return "equirectangular" if read_projection(path) == "equirectangular" else None


def exif_camera(path: Path) -> dict[str, Any]:
    """
    Calcula la cámara SIMPLE_RADIAL inicial de una foto desde su EXIF.

    La focal en píxeles sale de la focal equivalente de 35 mm multiplicada por el zoom
    digital, que DJI no incluye en FocalLengthIn35mmFilm. El punto principal queda en
    el centro y la distorsión radial empieza en 0, porque el EXIF no la informa. Lanza
    ValueError si falta la focal equivalente.

    Args:
        path (Path): Foto original con EXIF.

    Returns:
        dict[str, Any]: key agrupa fotos de la misma cámara física y modo de toma;
            params es [f, cx, cy, k] para SIMPLE_RADIAL.
    """
    with Image.open(path) as image:
        width, height = image.size
        exif = image.getexif()
    sub = exif.get_ifd(EXIF_IFD)
    model = str(exif.get(TAG_MODEL, "desconocido")).strip("\x00 ")
    focal_35mm = sub.get(TAG_FOCAL_35MM)
    if not focal_35mm:
        raise ValueError(f"La foto no tiene FocalLengthIn35mmFilm: {path}")
    zoom = float(sub.get(TAG_DIGITAL_ZOOM) or 1.0) or 1.0
    focal = float(focal_35mm) * zoom * width / FILM_WIDTH_MM
    return {
        "key": f"{model}_{width}x{height}_f{float(focal_35mm):g}_z{zoom:g}",
        "model": model,
        "width": width,
        "height": height,
        "focal_35mm": float(focal_35mm),
        "digital_zoom": zoom,
        "params": [focal, width / 2, height / 2, 0.0],
    }


def read_gps(path: Path) -> tuple[float, float, float] | None:
    """
    Lee la posición GPS del dron desde el XMP de DJI.

    Usa AbsoluteAltitude, que coincide con la altitud GPS del EXIF; RelativeAltitude
    se mide desde el despegue y cambia entre vuelos.

    Args:
        path (Path): Foto JPEG original de DJI.

    Returns:
        tuple[float, float, float] | None: Latitud y longitud en grados y altitud en
            metros, o None si la foto no trae los tres campos.
    """
    with Path(path).open("rb") as stream:
        match = XMP_PATTERN.search(stream.read(1 << 20))
    if match is None:
        return None
    xmp = match.group(0).decode("utf-8", "ignore")
    values = []
    for field in ("GpsLatitude", "GpsLongitude", "AbsoluteAltitude"):
        found = re.search(rf'drone-dji:{field}="([^"]+)"', xmp)
        if found is None:
            return None
        values.append(float(found.group(1)))
    return values[0], values[1], values[2]
