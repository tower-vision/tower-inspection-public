"""Localización de fijaciones y bordes de placas en perfiles pintados."""

import math
from typing import NamedTuple

import cv2
import numpy as np


class Bolt(NamedTuple):
    x: int
    y: int
    radius: float


def fasteners(rgb, support):
    """Recibe pintura roja y RGB muestreados cada 2 px. Devuelve coordenadas nativas."""
    holes = cv2.morphologyEx(
        (~support).astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8")
    )
    _, _, stats, centroids = cv2.connectedComponentsWithStats(holes)
    w, h, area = stats[:, 2:].T
    ids = np.flatnonzero(
        (np.minimum(w, h) >= 5)
        & (np.maximum(w, h) <= 36)
        & (np.maximum(w, h) < 1.6 * np.minimum(w, h))
        & (area > 0.54 * w * h)
        & (area > 25)
    )
    yy, xx = np.mgrid[-36:37, -36:37]
    distance = np.hypot(xx, yy)
    candidates = []
    for index in ids:
        x, y = map(round, centroids[index])
        if min(x, y, rgb.shape[0] - y, rgb.shape[1] - x) < 38:
            continue
        r = math.sqrt(area[index] / math.pi)
        roi = np.s_[y - 36 : y + 37, x - 36 : x + 37]
        ring = (distance > 1.18 * r) & (distance < 1.64 * r)
        if support[roi][ring].mean() < 0.72:
            continue
        core = rgb[roi][distance < 0.8 * r]
        red, green, blue = core.mean(axis=0)
        if red - green > 12 or green - blue > 11 or blue - red > 61:
            continue
        candidates.append(Bolt(2 * x, 2 * y, round(2 * r, 2)))
    # Varias fijaciones de tamaño semejante sobre una placa. Descarta
    # muchos huecos aislados, incluidos defectos reales de pintura.
    return [
        a
        for a in candidates
        if any(
            0.68 * a.radius < b.radius < 1.47 * a.radius
            and 2.05 * a.radius < math.hypot(a.x - b.x, a.y - b.y) < 10 * a.radius
            for b in candidates
        )
    ]


def joint_frame(gray, surface, radius, style, rng):
    """Coordenadas tangencial y normal, más el soporte que protege la fijación."""
    mid = gray.shape[0] // 2
    y, x = np.mgrid[-mid:mid, -mid:mid]
    d = np.hypot(x, y)
    # Rechazar los huecos que dejan ver pintura, tierra o pasto entre perfiles.
    # La cabeza metálica ocupa casi todo el centro a resolución nativa.
    if surface[d < radius * 0.8].mean() > 0.2:
        return None
    safe = (d > radius * 1.04) & (
        cv2.erode(surface.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    )
    if style == "collar":
        # Seguir un sector del contorno real de la arandela, incluidas sus
        # asimetrías por perspectiva. El ángulo puede cruzar la discontinuidad de pi.
        angle = rng.uniform(-math.pi, math.pi)
        delta = np.arctan2(y, x) - angle
        u = (radius + 3) * np.arctan2(np.sin(delta), np.cos(delta))
        boundary = (d < 1.5 * radius) & ~surface | (d < radius)
        gap = cv2.distanceTransform((~boundary).astype("uint8"), cv2.DIST_L2, 5)
        v = gap - rng.uniform(2.5, 4.0)
        return u, v, safe
    # Buscar la transición recta entre dos caras pintadas junto al bulón.
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(
        gray.astype("uint8")
    )[0]
    if lines is None:
        return None
    for x1, y1, x2, y2 in rng.permutation(lines.reshape(-1, 4) - mid):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < max(22, 1.9 * radius):
            continue
        tx, ty = (x2 - x1) / length, (y2 - y1) / length
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if not 1.5 * radius < math.hypot(cx, cy) < min(48, 5 * radius):
            continue
        # Exigir contraste consistente y pintura en ambos lados. Evita usar
        # una rama, un cable o el contorno exterior como junta entre perfiles.
        t = np.linspace(-0.38, 0.38, 15) * length
        offsets = np.array([-4, 4])[:, None]
        sx = np.rint(mid + cx + t * tx - ty * offsets).astype(int)
        sy = np.rint(mid + cy + t * ty + tx * offsets).astype(int)
        if (
            np.any(sx < 0)
            or np.any(sy < 0)
            or np.any(sx >= 2 * mid)
            or np.any(sy >= 2 * mid)
        ):
            continue
        if surface[sy, sx].mean(axis=1).min() < 0.8:
            continue
        difference = gray[sy[1], sx[1]] - gray[sy[0], sx[0]]
        if max((difference > 12).sum(), (difference < -12).sum()) < 11:
            continue
        u = (x - cx) * tx + (y - cy) * ty
        across = ((y - cy) * tx - (x - cx) * ty) * np.sign(np.median(difference))
        return u, across - 3.2, safe & (across > 0) & (np.abs(u) < length / 2)
    return None
