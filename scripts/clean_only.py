"""Recorta y limpia una nube densa SIN mallar; guarda cleaned.ply.

Hace exactamente el preproceso de densify_reconstruction (src/pipelines/densify.py) con
entrada PLY, hasta antes de poisson_mesh: lee la nube, la lleva al sistema de la torre,
recorta el cerco, vuelve al sistema de COLMAP y la limpia. Sirve para mallar en otra
máquina cuando el Poisson de Open3D falla en esta.

Desde la raíz del proyecto:

    python -m scripts.clean_only \
        --input artifacts/reconstruction/T02_dense_all/fused.ply \
        --sparse artifacts/reconstruction/T02_dense_all/sparse/0 \
        --output artifacts/reconstruction/T02_tower_clean \
        --voxel-size 0.005
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import pycolmap

from src.reconstruction.dense import clean_cloud, crop_square
from src.reconstruction.sfm import tower_frame

# Cerco de T02 medido en la vista superior de la nube densa (notebook 05).
FENCE = dict(center=(0.405, 0.366), half_side=1.215, angle_deg=-17.75, top=3.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="Nube densa .ply (fused.ply).")
    parser.add_argument("--sparse", required=True, help="Modelo SfM (sparse/0).")
    parser.add_argument("--output", required=True, help="Carpeta nueva o vacía.")
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--no-region", action="store_true", help="No recortar el cerco.")
    args = parser.parse_args()

    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"La salida debe ser una carpeta nueva o vacía: {output}")
    output.mkdir(parents=True, exist_ok=True)

    fused = o3d.io.read_point_cloud(args.input)
    cloud = fused
    if not args.no_region:
        frame = tower_frame(pycolmap.Reconstruction(Path(args.sparse)))
        cloud = crop_square(o3d.geometry.PointCloud(fused).transform(frame), **FENCE)
        cloud.transform(np.linalg.inv(frame))  # vuelve al sistema de COLMAP
    cleaned = clean_cloud(cloud, voxel_size=args.voxel_size)
    o3d.io.write_point_cloud(str(output / "cleaned.ply"), cleaned)

    print(f"puntos de la nube densa : {len(fused.points):,}")
    print(f"puntos dentro del cerco : {len(cloud.points):,}   (notebook 05: 1,626,534)")
    print(f"puntos de la nube limpia: {len(cleaned.points):,}   (notebook 05:   957,916)")
    print(f"normales: {cleaned.has_normals()}  colores: {cleaned.has_colors()}")
    print(f"Guardado: {output / 'cleaned.ply'}")


if __name__ == "__main__":
    main()
