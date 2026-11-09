"""Densificación MVS con el CLI de COLMAP, limpieza y mallado Poisson."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import open3d as o3d


def _colmap(command: str, **options: object) -> None:
    """Ejecuta un comando del CLI de COLMAP y falla si termina con error."""
    if shutil.which("colmap") is None:
        raise RuntimeError("No se encontró el CLI 'colmap' (compilado con CUDA).")
    args = ["colmap", command]
    for key, value in options.items():
        args += [f"--{key}", str(value)]
    subprocess.run(args, check=True)


def densify(
    sparse_dir: Path, images_dir: Path, workspace_dir: Path, max_image_size: int
) -> Path:
    """Corre undistort, PatchMatch (GPU) y fusión; devuelve la nube fused.ply.

    Se usa el CLI porque el pycolmap de pip no trae CUDA y PatchMatch lo exige.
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
    """Submuestrea por vóxel y quita outliers estadísticos; no modifica la entrada."""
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
    """Malla Poisson y descarte de la superficie inventada en zonas sin puntos.

    La grilla cubre toda la nube con 2^depth celdas por lado: conviene recortar la
    nube a la zona de interés para que las celdas sean más finas que las barras.
    ``point_weight`` pega la superficie a los puntos (más alto, menos suavizado) y
    ``linear_fit`` interpola la posición de los vértices dentro de cada celda.
    La fusión de COLMAP ya escribe normales orientadas; solo se estiman si faltan.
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
    """Versión liviana de la malla (decimación cuádrica) para gráficos interactivos."""
    simple = mesh.simplify_quadric_decimation(target_triangles)
    simple.remove_unreferenced_vertices()
    simple.compute_vertex_normals()
    return simple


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
