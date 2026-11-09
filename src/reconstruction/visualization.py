"""Análisis y figuras de una reconstrucción ya calculada (SfM, MVS y malla).

Todas las funciones trabajan en el "sistema de la torre": el eje z es la vertical
y el origen está en el centro de las órbitas del dron. Se obtiene con
``tower_frame``; la escala sigue siendo la arbitraria de COLMAP.
"""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
import plotly.graph_objects as go
import pycolmap
from PIL import Image

from src.reconstruction.sfm import camera_metadata


def unique_images(folders: list[Path], pattern: str = "DJI_*.JPG") -> pd.DataFrame:
    """Cuenta las fotos de cada carpeta y las repetidas (mismo SHA-256) entre ellas."""
    seen, rows = set(), []
    for folder in folders:
        files = sorted(Path(folder).glob(pattern))
        hashes = set()
        for path in files:
            with path.open("rb") as stream:
                hashes.add(hashlib.file_digest(stream, "sha256").hexdigest())
        new = hashes - seen
        seen |= new
        rows.append({"carpeta": Path(folder).name, "fotos": len(files),
                     "repetidas": len(files) - len(new), "usadas": len(new)})
    table = pd.DataFrame(rows).set_index("carpeta")
    table.loc["total"] = table.sum()
    return table


def sfm_metrics(model: pycolmap.Reconstruction) -> pd.Series:
    """Métricas principales de un modelo SfM."""
    return pd.Series({
        "imágenes registradas": model.num_reg_images(),
        "cámaras estimadas": model.num_cameras(),
        "puntos 3D": f"{model.num_points3D():,}",
        "error de reproyección medio [px]": round(model.compute_mean_reprojection_error(), 2),
        "track medio [vistas por punto]": round(model.compute_mean_track_length(), 1),
    }, name="SfM")


def tower_frame(model: pycolmap.Reconstruction) -> np.ndarray:
    """Transformación 4x4 del sistema de COLMAP al sistema de la torre.

    La vertical es el promedio del eje "arriba" de las cámaras (el dron vuela casi
    sin rolar) y el origen, la mediana horizontal de las posiciones de las cámaras.
    """
    meta = camera_metadata(model)
    up = np.array(meta["up"]) / np.linalg.norm(meta["up"])
    x_axis = np.cross([0, 1, 0], up)
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.stack([x_axis, np.cross(up, x_axis), up])
    centers = np.array(meta["positions"]) @ rotation.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:2, 3] = -np.median(centers[:, :2], axis=0)
    return transform


def apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Aplica una transformación 4x4 a puntos de forma (N, 3)."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def plot_sparse(model: pycolmap.Reconstruction, frame: np.ndarray, title: str = "",
                half_width: float = 5):
    """Vista lateral y superior de la nube dispersa con la posición de las cámaras."""
    points = apply(frame, np.array([p.xyz for p in model.points3D.values()]))
    colors = np.array([p.color for p in model.points3D.values()]) / 255
    cameras = apply(frame, np.array([im.projection_center() for im in model.images.values()]))
    keep = np.all(np.abs(points[:, :2]) < half_width, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, (i, j), name in zip(axes, [(0, 2), (0, 1)], ["Vista lateral", "Vista superior"]):
        ax.scatter(points[keep, i], points[keep, j], s=0.2, c=colors[keep])
        ax.scatter(cameras[:, i], cameras[:, j], s=3, c="red", label="cámaras")
        ax.set(title=name, aspect="equal", xlabel="x", ylabel="zy"[j == 1],
               xlim=(-half_width, half_width))
    axes[0].set_ylim(np.percentile(points[keep, 2], 0.5) - 0.5, cameras[:, 2].max() + 1)
    axes[1].set_ylim(-half_width, half_width)
    axes[1].legend(loc="upper right", markerscale=4)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def render(geometry, front, lookat=(0, 0, -2), zoom=0.55, size=(600, 900), point_size=1.5):
    """Imagen de una nube o malla con Open3D, sin abrir ventana (z es la vertical)."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=size[0], height=size[1])
    vis.add_geometry(geometry)
    options = vis.get_render_option()
    options.point_size, options.mesh_show_back_face = point_size, True
    view = vis.get_view_control()
    view.set_lookat(lookat)
    view.set_up([0, 0, 1])
    view.set_front(front)
    view.set_zoom(zoom)
    vis.poll_events()
    vis.update_renderer()
    image = np.asarray(vis.capture_screen_float_buffer(True))
    vis.destroy_window()
    return image


def show_images(images, title: str, figsize=(8, 6)):
    """Muestra una o más imágenes en una fila, sin ejes."""
    fig, axes = plt.subplots(1, len(images), figsize=figsize, squeeze=False)
    for ax, image in zip(axes[0], images):
        ax.imshow(image)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def crop_square(cloud, center, half_side: float, angle_deg: float, top: float, margin=0.05):
    """Recorta la nube a un prisma de base cuadrada girada, desde el suelo hasta ``top``.

    El suelo se estima como la altura con más puntos dentro del cuadrado.
    """
    angle = np.radians(angle_deg)
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    points = np.asarray(cloud.points)
    local = (points[:, :2] - center) @ rotation.T
    inside = np.all(np.abs(local) <= half_side + margin, axis=1)
    counts, edges = np.histogram(points[inside, 2], bins=400)
    ground = edges[counts.argmax()]
    inside &= (points[:, 2] > ground - 0.15) & (points[:, 2] < top)
    return cloud.select_by_index(np.flatnonzero(inside))


def plot_cloud_3d(cloud, title: str, height: int = 750) -> go.Figure:
    """Gráfico 3D interactivo (rotar, zoom, desplazar) de una nube con colores."""
    xyz = np.asarray(cloud.points)
    rgb = (np.asarray(cloud.colors) * 255).astype(int)
    fig = go.Figure(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", hoverinfo="skip",
        marker=dict(size=1.5, color=[f"rgb({r},{g},{b})" for r, g, b in rgb]),
    ))
    fig.update_layout(
        title=f"{title} ({len(xyz):,} puntos)", height=height,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                   zaxis_visible=False, camera=dict(eye=dict(x=1.2, y=-1.2, z=0.3))),
    )
    return fig


def project(model: pycolmap.Reconstruction, image: pycolmap.Image, points: np.ndarray):
    """Píxeles donde caen ``points`` (sistema de COLMAP) en una foto, si están en cuadro."""
    camera = model.cameras[image.camera_id]
    in_camera = apply(image.cam_from_world().matrix(), points)
    uv = camera.img_from_cam(in_camera[in_camera[:, 2] > 0])
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < camera.width) & (uv[:, 1] >= 0) & (uv[:, 1] < camera.height)
    return uv[inside]


def plot_projection(model, frame, points, photo_dirs: list[Path], title: str = "",
                    n_views: int = 2):
    """Proyecta ``points`` (sistema de la torre) sobre las tomas oblicuas que más los ven.

    Elige vistas tomadas desde alturas distintas, para mostrar la torre desde
    más de un ángulo.
    """
    to_colmap = np.linalg.inv(frame)
    world = apply(to_colmap, points)
    up = frame[2, :3]
    oblique = [im for im in model.images.values() if im.viewing_direction() @ up > -0.7]
    oblique.sort(key=lambda im: -len(project(model, im, world)))
    views = []
    for image in oblique:
        height = apply(frame, image.projection_center()[None])[0, 2]
        if all(abs(height - h) > 2 for _, h in views):
            views.append((image, height))
        if len(views) == n_views:
            break

    fig, axes = plt.subplots(1, n_views, figsize=(6 * n_views, 4.8), squeeze=False)
    for ax, (image, _) in zip(axes[0], views):
        photo = next(Path(d) / image.name for d in photo_dirs if (Path(d) / image.name).exists())
        uv = project(model, image, world)
        ax.imshow(Image.open(photo))
        ax.scatter(uv[:, 0], uv[:, 1], s=1, c="yellow", alpha=0.5)
        ax.set_title(image.name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
