"""Geometría de fusión en el marco de COLMAP y píxeles de la foto original."""

from __future__ import annotations

import numpy as np
import pandas as pd

DENSE_HIT_COLUMNS = (
    "image",
    "x",
    "y",
    "status",
    "X",
    "Y",
    "Z",
    "t_hit",
    "depth",
    "n_near",
    "n_group",
    "depth_spread",
)


def _call(x):
    return x() if callable(x) else x


def pose_cam_from_world(image) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (R, t) con ``x_cam = R @ x_world + t``."""
    try:
        m = np.asarray(_call(image.cam_from_world).matrix(), dtype=float)
        return m[:3, :3], m[:3, 3]
    except AttributeError:  # pycolmap antiguo
        return np.asarray(image.rotation_matrix(), float), np.asarray(image.tvec, float)


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def _cam_from_img(cam, xy: np.ndarray) -> np.ndarray:
    """Coordenadas normalizadas (x/z, y/z), con la distorsión del modelo deshecha."""
    fn = getattr(cam, "cam_from_img", None) or cam.image_to_world
    out = []
    for p in np.atleast_2d(xy):
        r = fn(np.asarray(p, dtype=float))
        out.append(
            np.full(2, np.nan) if r is None else np.asarray(r, float).reshape(-1)[:2]
        )
    return np.array(out)


def scale_xy_to_camera(xy: np.ndarray, photo_size: tuple[int, int], cam) -> np.ndarray:
    """Lleva píxeles de la foto original al tamaño con que COLMAP registró la cámara.

    Si el pipeline redimensionó las fotos (p. ej. ``max_image_size``), los
    parámetros de la cámara están en ese tamaño y el punto debe escalarse igual.
    """
    W, H = photo_size
    sx, sy = cam.width / W, cam.height / H
    if abs(sx - sy) / max(sx, sy) > 0.01:
        raise ValueError(
            f"La relación de aspecto cambió: foto {W}x{H}, cámara {cam.width}x{cam.height}."
        )
    return np.atleast_2d(xy).astype(float) * np.array([sx, sy])


def locate_points_dense(
    model,
    image_name: str,
    xy,
    cloud,
    photo_size=None,
    radius_px: float = 15.0,
    min_points: int = 5,
    depth_band: float = 0.03,
) -> pd.DataFrame:
    """Eleva puntos 2D a 3D con la nube densa, sin pasar por la malla.

    La nube (``cloud``, array N×3 en el marco de COLMAP) se proyecta en la foto.
    Para cada punto anotado se toman los puntos de la nube que caen a menos de
    ``radius_px`` (píxeles de la cámara del modelo) y se busca el grupo más
    cercano a la cámara con al menos ``min_points`` puntos dentro de una banda de
    profundidad ``depth_band`` (relativa). Esa exigencia descarta puntos sueltos
    delante de la superficie y las barras del fondo que se ven entre las del frente.
    La posición 3D es la del rayo del píxel a la profundidad mediana del grupo.

    ``status``:
      * ``no_hit``  no hay material medido a esa altura de la foto.
      * ``ok``      hay un grupo de puntos que respalda el impacto.
    """
    image = model.find_image_with_name(image_name)
    if image is None:
        raise KeyError(f"'{image_name}' no está en el modelo")
    if not _call(image.has_pose):
        raise ValueError(
            f"'{image_name}' está en el modelo pero sin pose (no registrada)"
        )

    xy = np.atleast_2d(xy).astype(float)
    cam = model.cameras[image.camera_id]
    xy_cam = scale_xy_to_camera(xy, photo_size, cam) if photo_size is not None else xy
    R, t = pose_cam_from_world(image)
    origin = camera_center(R, t)

    # Proyección de la nube a la foto (solo lo que está delante de la cámara).
    cloud = np.asarray(cloud, dtype=float)
    Xc = cloud @ R.T + t
    front = Xc[:, 2] > 1e-9
    Xc = Xc[front]
    uv = np.asarray(cam.img_from_cam(Xc), float).reshape(-1, 2)
    z = Xc[:, 2]

    rows = []
    for p_img, p_cam in zip(xy, xy_cam):
        near = np.flatnonzero(
            np.hypot(uv[:, 0] - p_cam[0], uv[:, 1] - p_cam[1]) <= radius_px
        )
        group = None
        if len(near) >= min_points:
            order = near[np.argsort(z[near])]
            zs = z[order]
            j = np.searchsorted(zs, zs * (1 + depth_band), side="right")
            enough = np.flatnonzero(j - np.arange(len(zs)) >= min_points)
            if len(enough):
                k = enough[0]
                group = order[k : j[k]]
        if group is None:
            rows.append(
                dict(
                    image=image_name,
                    x=p_img[0],
                    y=p_img[1],
                    status="no_hit",
                    X=np.nan,
                    Y=np.nan,
                    Z=np.nan,
                    t_hit=np.nan,
                    depth=np.nan,
                    n_near=len(near),
                    n_group=0,
                    depth_spread=np.nan,
                )
            )
            continue
        depth = float(np.median(z[group]))
        d_cam = np.r_[_cam_from_img(cam, p_cam[None, :])[0], 1.0]
        X_cam = d_cam / d_cam[2] * depth  # punto del rayo con z = depth
        X = R.T @ (X_cam - t)
        rows.append(
            dict(
                image=image_name,
                x=p_img[0],
                y=p_img[1],
                status="ok",
                X=X[0],
                Y=X[1],
                Z=X[2],
                t_hit=float(np.linalg.norm(X - origin)),
                depth=depth,
                n_near=len(near),
                n_group=len(group),
                depth_spread=float((z[group].max() - z[group].min()) / depth),
            )
        )
    return pd.DataFrame(rows, columns=DENSE_HIT_COLUMNS)


def apply_frame(frame: np.ndarray, X) -> np.ndarray:
    """Aplica un 4×4 (p. ej. ``viz.tower_frame(model)``) a puntos (N,3) o (3,)."""
    X = np.atleast_2d(np.asarray(X, float))
    return (X @ np.asarray(frame)[:3, :3].T) + np.asarray(frame)[:3, 3]
