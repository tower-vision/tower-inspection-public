"""Densificación y mallado a partir de una salida de reconstruct() o de una nube."""

import json
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d
import pycolmap

from src.pipelines.reconstruct import _write_json
from src.reconstruction.dense import (
    clean_cloud,
    crop_square,
    densify,
    poisson_mesh,
    simplify_mesh,
)
from src.reconstruction.sfm import tower_frame


def densify_reconstruction(
    input_path: Path | str,
    output_dir: Path | str,
    max_image_size: int = 2400,
    voxel_size: float = 0.0,
    poisson_depth: int = 10,
    density_quantile: float = 0.05,
    point_weight: float = 2.0,
    linear_fit: bool = False,
    sparse_dir: Path | str | None = None,
    region: dict | None = None,
    preview_triangles: int | None = None,
) -> Path:
    """
    Densifica, limpia y malla una reconstrucción en una carpeta nueva.

    Escribe cleaned.ply y mesh.ply, y genera mvs/fused.ply si ejecuta MVS. Con una
    entrada PLY usa esa nube sin copiarla. El recorte vuelve al sistema de COLMAP para
    mantener la alineación con las poses de las cámaras. La entrada se conserva sin
    cambios.

    Args:
        input_path (Path | str): Carpeta generada por reconstruct para ejecutar MVS con
            GPU, o archivo PLY ya denso para limpiar y mallar.
        output_dir (Path | str): Carpeta nueva de resultados, sin contener ni estar
            dentro de la entrada.
        max_image_size (int): Dimensión máxima en píxeles de las imágenes para MVS.
        voxel_size (float): Tamaño del vóxel de submuestreo; un valor no positivo lo
            omite.
        poisson_depth (int): Profundidad del octree de Poisson; controla la resolución
            de la malla.
        density_quantile (float): Cuantil de densidad por debajo del cual se eliminan
            vértices.
        point_weight (float): Peso de ajuste de Poisson a los puntos; valores mayores
            suavizan menos.
        linear_fit (bool): Si se interpola linealmente la posición de los vértices de
            Poisson.
        sparse_dir (Path | str | None): Modelo SfM para orientar el recorte. Se infiere
            al usar una carpeta de reconstruct.
        region (dict | None): Argumentos de crop_square (center, half_side, angle_deg,
            top y margin opcional) en el sistema de la torre; None no recorta.
        preview_triangles (int | None): Objetivo de triángulos de mesh_preview.ply; None
            omite esa salida.

    Returns:
        Path: Ruta absoluta al summary.json de densificación y mallado.
    """
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    input_dir = input_path if input_path.is_dir() else input_path.parent
    if output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise ValueError("La salida no puede contener ni estar dentro de la entrada.")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(
            f"La salida debe ser una carpeta nueva o vacía: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    if input_path.is_dir():
        sfm = json.loads((input_dir / "summary.json").read_text(encoding="utf-8"))
        model_id = sfm["reconstruction"]["main_model_id"]
        fused_path = densify(
            input_dir / "sparse" / str(model_id),
            input_dir / "images",
            output_dir / "mvs",
            max_image_size=max_image_size,
        )
    else:
        fused_path = input_path
    if input_path.is_dir() and sparse_dir is None:
        sparse_dir = input_dir / "sparse" / str(model_id)
    # El visor busca cameras.json junto a cada PLY para dibujar las tomas.
    if (input_dir / "cameras.json").is_file():
        shutil.copy2(input_dir / "cameras.json", output_dir / "cameras.json")

    fused = o3d.io.read_point_cloud(str(fused_path))
    cloud = fused
    if region is not None:
        if sparse_dir is None:
            raise ValueError("Recortar una región requiere sparse_dir.")
        frame = tower_frame(pycolmap.Reconstruction(Path(sparse_dir)))
        cloud = crop_square(o3d.geometry.PointCloud(fused).transform(frame), **region)
        cloud.transform(np.linalg.inv(frame))
    cleaned = clean_cloud(cloud, voxel_size=voxel_size)
    mesh = poisson_mesh(
        cleaned,
        depth=poisson_depth,
        density_quantile=density_quantile,
        point_weight=point_weight,
        linear_fit=linear_fit,
    )
    o3d.io.write_point_cloud(str(output_dir / "cleaned.ply"), cleaned)
    o3d.io.write_triangle_mesh(str(output_dir / "mesh.ply"), mesh)
    preview = None
    if preview_triangles is not None:
        preview = simplify_mesh(mesh, preview_triangles)
        o3d.io.write_triangle_mesh(str(output_dir / "mesh_preview.ply"), preview)

    summary_path = output_dir / "summary.json"
    _write_json(
        summary_path,
        {
            "input": str(input_path),
            "fused": str(fused_path),
            "config": {
                "max_image_size": max_image_size,
                "voxel_size": voxel_size,
                "poisson_depth": poisson_depth,
                "density_quantile": density_quantile,
                "point_weight": point_weight,
                "linear_fit": linear_fit,
                "sparse_dir": None if sparse_dir is None else str(sparse_dir),
                "region": region,
                "preview_triangles": preview_triangles,
            },
            "num_fused_points": len(fused.points),
            "num_region_points": len(cloud.points),
            "num_cleaned_points": len(cleaned.points),
            "num_mesh_vertices": len(mesh.vertices),
            "num_mesh_triangles": len(mesh.triangles),
            "num_preview_triangles": None if preview is None else len(preview.triangles),
        },
    )
    return summary_path
