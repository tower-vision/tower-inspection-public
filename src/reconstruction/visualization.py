"""Análisis y figuras de una reconstrucción ya calculada (SfM y MVS).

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

# Re-exportadas para usarlas desde los notebooks junto con las figuras.
from src.reconstruction.dense import crop_square  # noqa: F401
from src.reconstruction.sfm import tower_frame  # noqa: F401


def unique_images(folders: list[Path], pattern: str = "DJI_*.JPG") -> pd.DataFrame:
    """
    Cuenta las fotos de cada carpeta y sus duplicados por SHA-256.

    Args:
        folders (list[Path]): Carpetas a recorrer en orden; cada foto única se atribuye
            a la primera carpeta donde aparece.
        pattern (str): Patrón glob de archivos dentro de cada carpeta, por defecto
            DJI_*.JPG.

    Returns:
        pd.DataFrame: Tabla indexada por carpeta, con fotos, repetidas y usadas, y una
            fila total.
    """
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
    """
    Resume las métricas principales de una reconstrucción SfM.

    Args:
        model (pycolmap.Reconstruction): Modelo disperso que se desea analizar.

    Returns:
        pd.Series: Imágenes registradas, cámaras, puntos 3D, error de reproyección en
            píxeles y longitud media de tracks.
    """
    return pd.Series({
        "imágenes registradas": model.num_reg_images(),
        "cámaras estimadas": model.num_cameras(),
        "puntos 3D": f"{model.num_points3D():,}",
        "error de reproyección medio [px]": round(model.compute_mean_reprojection_error(), 2),
        "track medio [vistas por punto]": round(model.compute_mean_track_length(), 1),
    }, name="SfM")


def apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Transforma un conjunto de puntos tridimensionales.

    Args:
        transform (np.ndarray): Matriz afín 3x4 u homogénea 4x4 con rotación y
            traslación.
        points (np.ndarray): Coordenadas de entrada con forma (N, 3).

    Returns:
        np.ndarray: Puntos transformados con forma (N, 3).
    """
    return points @ transform[:3, :3].T + transform[:3, 3]


def plot_sparse(model: pycolmap.Reconstruction, frame: np.ndarray, title: str = "",
                half_width: float = 5):
    """
    Grafica vistas lateral y superior de la nube dispersa y sus cámaras.

    Args:
        model (pycolmap.Reconstruction): Modelo SfM con puntos, colores y cámaras.
        frame (np.ndarray): Transformación 4x4 de COLMAP al sistema de la torre.
        title (str): Título general de la figura.
        half_width (float): Semiancho horizontal de la región visible, en unidades de la
            reconstrucción.

    Returns:
        matplotlib.figure.Figure: Figura con dos vistas de la reconstrucción.
    """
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
    """
    Renderiza una nube en Open3D con z como vertical.

    Crea una ventana invisible para capturar la imagen y la destruye al terminar.

    Args:
        geometry (o3d.geometry.PointCloud): Nube que se desea visualizar.
        front (tuple[float, float, float] | np.ndarray): Dirección frontal de la cámara
            de Open3D.
        lookat (tuple[float, float, float]): Punto al que apunta la cámara.
        zoom (float): Factor de zoom del control de vista de Open3D.
        size (tuple[int, int]): Ancho y alto de la imagen resultante, en píxeles.
        point_size (float): Tamaño de los puntos al renderizar una nube.

    Returns:
        np.ndarray: Imagen RGB de flotantes con forma (alto, ancho, 3).
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=size[0], height=size[1])
    vis.add_geometry(geometry)
    options = vis.get_render_option()
    options.point_size = point_size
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
    """
    Muestra una secuencia de imágenes en una fila sin ejes.

    Args:
        images (list[np.ndarray | Image.Image]): Secuencia no vacía de imágenes
            admitidas por imshow.
        title (str): Título general de la figura.
        figsize (tuple[float, float]): Ancho y alto de la figura de Matplotlib, en
            pulgadas.

    Returns:
        matplotlib.figure.Figure: Figura que contiene las imágenes.
    """
    fig, axes = plt.subplots(1, len(images), figsize=figsize, squeeze=False)
    for ax, image in zip(axes[0], images):
        ax.imshow(image)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_cloud_3d(cloud, title: str, height: int = 750) -> go.Figure:
    """
    Crea un gráfico 3D interactivo de una nube de puntos con colores.

    Args:
        cloud (o3d.geometry.PointCloud): Nube con un color RGB por punto.
        title (str): Título al que se añade la cantidad de puntos.
        height (int): Altura del gráfico en píxeles.

    Returns:
        go.Figure: Figura Plotly que permite rotar, desplazar y ampliar la nube.
    """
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
    """
    Proyecta puntos de COLMAP sobre una imagen y conserva los visibles.

    Args:
        model (pycolmap.Reconstruction): Modelo que contiene la calibración de la cámara
            de la imagen.
        image (pycolmap.Image): Imagen registrada cuya pose se usa para la proyección.
        points (np.ndarray): Puntos con forma (N, 3) expresados en el sistema de COLMAP.

    Returns:
        np.ndarray: Coordenadas (u, v) en píxeles de los puntos delante de la cámara y
            dentro del cuadro, con forma (M, 2).
    """
    camera = model.cameras[image.camera_id]
    in_camera = apply(image.cam_from_world().matrix(), points)
    uv = camera.img_from_cam(in_camera[in_camera[:, 2] > 0])
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < camera.width) & (uv[:, 1] >= 0) & (uv[:, 1] < camera.height)
    return uv[inside]
