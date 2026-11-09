"""Densificación MVS con el CLI de COLMAP, limpieza y mallado Poisson."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import open3d as o3d


def _colmap(command: str, **options: object) -> None:
    """
    Ejecuta un comando del CLI de COLMAP y comprueba su resultado.

    Requiere colmap en PATH y una compilación con CUDA para PatchMatch. Lanza
    RuntimeError si falta el ejecutable y CalledProcessError si falla.

    Args:
        command (str): Subcomando de COLMAP, por ejemplo, patch_match_stereo.
        **options (object): Opciones convertidas a pares --clave valor en la línea de
            comandos.

    Returns:
        None: No devuelve ningún valor.
    """
    if shutil.which("colmap") is None:
        raise RuntimeError("No se encontró el CLI 'colmap' (compilado con CUDA).")
    args = ["colmap", command]
    for key, value in options.items():
        args += [f"--{key}", str(value)]
    subprocess.run(args, check=True)


def densify(
    sparse_dir: Path, images_dir: Path, workspace_dir: Path, max_image_size: int
) -> Path:
    """
    Corrige imágenes, ejecuta PatchMatch en GPU y fusiona una nube densa.

    Usa el CLI de COLMAP con CUDA porque PatchMatch requiere GPU.

    Args:
        sparse_dir (Path): Carpeta con el modelo disperso de COLMAP.
        images_dir (Path): Carpeta de imágenes referidas por el modelo disperso.
        workspace_dir (Path): Carpeta de trabajo MVS donde se escriben imágenes
            corregidas y profundidades.
        max_image_size (int): Dimensión máxima en píxeles de las imágenes corregidas.

    Returns:
        Path: Ruta a fused.ply dentro de workspace_dir.
    """
    fused_path = workspace_dir / "fused.ply"
    _colmap(
        "image_undistorter",
        image_path=images_dir,
        input_path=sparse_dir,
        output_path=workspace_dir,
        output_type="COLMAP",
        max_image_size=max_image_size,
    )
    _colmap("patch_match_stereo", workspace_path=workspace_dir)
    _colmap("stereo_fusion", workspace_path=workspace_dir, output_path=fused_path)
    return fused_path


def clean_cloud(
    cloud: o3d.geometry.PointCloud,
    voxel_size: float,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """
    Submuestrea una nube por vóxel y elimina puntos atípicos estadísticos.

    Args:
        cloud (o3d.geometry.PointCloud): Nube de entrada que se conserva sin cambios.
        voxel_size (float): Tamaño del vóxel; un valor no positivo omite el submuestreo.
        nb_neighbors (int): Cantidad de vecinos usada para detectar puntos atípicos.
        std_ratio (float): Multiplicador de la desviación estándar del umbral de
            descarte.

    Returns:
        o3d.geometry.PointCloud: Nube filtrada.
    """
    if voxel_size > 0:
        cloud = cloud.voxel_down_sample(voxel_size)
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors, std_ratio)
    return cloud


def poisson_mesh(
    cloud: o3d.geometry.PointCloud,
    depth: int,
    density_quantile: float,
    point_weight: float = 2.0,
    linear_fit: bool = False,
) -> o3d.geometry.TriangleMesh:
    """
    Reconstruye una malla Poisson y descarta vértices de baja densidad.

    Conviene recortar la nube a la región de interés para que la resolución permita
    representar las barras. Conserva las normales orientadas si ya existen.

    Args:
        cloud (o3d.geometry.PointCloud): Nube de entrada; si faltan normales, las estima
            y orienta sobre esta nube.
        depth (int): Profundidad del octree; la grilla cubre la nube con hasta 2**depth
            celdas por lado.
        density_quantile (float): Cuantil de densidad por debajo del cual se eliminan
            vértices.
        point_weight (float): Peso de ajuste a los puntos; un valor mayor reduce el
            suavizado.
        linear_fit (bool): Si se interpola linealmente la posición de los vértices
            dentro de cada celda.

    Returns:
        o3d.geometry.TriangleMesh: Malla filtrada con normales por vértice.
    """
    if not cloud.has_normals():
        cloud.estimate_normals()
        cloud.orient_normals_consistent_tangent_plane(k=30)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=depth, point_weight=point_weight, linear_fit=linear_fit
    )
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, density_quantile))
    mesh.compute_vertex_normals()
    return mesh


def simplify_mesh(mesh: o3d.geometry.TriangleMesh, target_triangles: int):
    """
    Reduce los triángulos de una malla mediante decimación cuádrica.

    Args:
        mesh (o3d.geometry.TriangleMesh): Malla original que se desea simplificar.
        target_triangles (int): Número objetivo de triángulos para la malla resultante.

    Returns:
        o3d.geometry.TriangleMesh: Malla simplificada, sin vértices sueltos y con
            normales recalculadas.
    """
    simple = mesh.simplify_quadric_decimation(target_triangles)
    simple.remove_unreferenced_vertices()
    simple.compute_vertex_normals()
    return simple


def crop_square(cloud, center, half_side: float, angle_deg: float, top: float, margin=0.05):
    """
    Recorta una nube a un prisma de base cuadrada girada.

    Estima el suelo como la altura más frecuente dentro de la base y conserva puntos
    desde 0.15 unidades por debajo del suelo hasta top.

    Args:
        cloud (o3d.geometry.PointCloud): Nube en el sistema de la torre, con z como
            vertical.
        center (tuple[float, float] | np.ndarray): Centro (x, y) de la base cuadrada.
        half_side (float): Mitad del lado del cuadrado, en unidades de la
            reconstrucción.
        angle_deg (float): Giro de la base respecto de los ejes horizontales, en grados.
        top (float): Altura z máxima del recorte, en unidades de la reconstrucción.
        margin (float): Margen adicional a cada lado de la base, en las mismas unidades.

    Returns:
        o3d.geometry.PointCloud: Nube recortada con los puntos del prisma.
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
