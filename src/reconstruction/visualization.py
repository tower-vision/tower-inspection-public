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
    Renderiza una nube o malla en Open3D con z como vertical.

    Crea una ventana invisible para capturar la imagen y la destruye al terminar.

    Args:
        geometry (o3d.geometry.PointCloud | o3d.geometry.TriangleMesh): Geometría que se
            desea visualizar.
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


def plot_mesh_3d(mesh, title: str, height: int = 750) -> go.Figure:
    """
    Crea un gráfico 3D interactivo de una malla con colores por vértice.

    Args:
        mesh (o3d.geometry.TriangleMesh): Malla triangular con colores por vértice;
            conviene simplificarla a unos 100 mil triángulos para una interacción
            fluida.
        title (str): Título al que se añade la cantidad de triángulos.
        height (int): Altura del gráfico en píxeles.

    Returns:
        go.Figure: Figura Plotly de la superficie coloreada.
    """
    xyz = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    rgb = (np.asarray(mesh.vertex_colors) * 255).astype(int)
    fig = go.Figure(go.Mesh3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        vertexcolor=[f"rgb({r},{g},{b})" for r, g, b in rgb], hoverinfo="skip",
        lighting=dict(ambient=0.6, diffuse=0.6, specular=0.1), flatshading=False,
    ))
    fig.update_layout(
        title=f"{title} ({len(faces):,} triángulos)", height=height,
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


def plot_projection(model, frame, points, photo_dirs: list[Path], title: str = "",
                    n_views: int = 2, max_points: int = 10_000):
    """
    Superpone puntos de la torre sobre las vistas oblicuas que más los ven.

    Ordena las vistas por cantidad de puntos visibles y exige más de dos unidades de
    diferencia de altura entre las seleccionadas, en la escala de la reconstrucción.

    Args:
        model (pycolmap.Reconstruction): Modelo SfM con las poses y calibraciones de las
            imágenes.
        frame (np.ndarray): Transformación 4x4 del sistema de COLMAP al sistema de la
            torre.
        points (np.ndarray): Puntos con forma (N, 3) expresados en el sistema de la
            torre.
        photo_dirs (list[Path]): Carpetas donde se buscan las fotos por su nombre
            registrado en el modelo.
        title (str): Título general de la figura.
        n_views (int): Número de paneles para vistas tomadas desde alturas distintas.
        max_points (int): Máximo de puntos superpuestos; si sobran, usa una muestra con
            semilla 0.

    Returns:
        matplotlib.figure.Figure: Figura con las fotografías seleccionadas y los puntos
            proyectados.
    """
    if len(points) > max_points:
        points = points[np.random.default_rng(0).choice(len(points), max_points, replace=False)]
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
