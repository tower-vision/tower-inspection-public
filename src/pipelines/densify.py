"""Densificación y mallado a partir de una salida de reconstruct() o de una nube."""

import json
import shutil
from pathlib import Path

import open3d as o3d

from src.pipelines.reconstruct import _write_json
from src.reconstruction.dense import clean_cloud, densify, poisson_mesh


def densify_reconstruction(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    max_image_size: int = 2400,
    voxel_size: float = 0.0,
    poisson_depth: int = 10,
    density_quantile: float = 0.05,
) -> Path:
    """Escribe fused.ply, cleaned.ply, mesh.ply y summary.json en una salida nueva.

    input_path es la carpeta de reconstruct() (corre MVS, requiere GPU) o una nube
    .ply ya densa (solo limpia y malla). La entrada nunca se modifica.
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
    # El visor busca cameras.json junto a cada PLY para dibujar las tomas.
    if (input_dir / "cameras.json").is_file():
        shutil.copy2(input_dir / "cameras.json", output_dir / "cameras.json")

    fused = o3d.io.read_point_cloud(str(fused_path))
    cleaned = clean_cloud(fused, voxel_size=voxel_size)
    mesh = poisson_mesh(cleaned, depth=poisson_depth, density_quantile=density_quantile)
    o3d.io.write_point_cloud(str(output_dir / "cleaned.ply"), cleaned)
    o3d.io.write_triangle_mesh(str(output_dir / "mesh.ply"), mesh)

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
            },
            "num_fused_points": len(fused.points),
            "num_cleaned_points": len(cleaned.points),
            "num_mesh_vertices": len(mesh.vertices),
            "num_mesh_triangles": len(mesh.triangles),
        },
    )
    return summary_path
