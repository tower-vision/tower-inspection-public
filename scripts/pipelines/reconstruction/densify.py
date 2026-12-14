r"""Densifica una reconstrucción, o recorta y limpia una nube PLY existente.
Desde la raíz, ejecutar MVS (requiere CLI de COLMAP con CUDA):
    .venv/bin/python -m scripts.pipelines.reconstruction.densify \
      --input artifacts/reconstruction/T02_sfm \
      --output artifacts/reconstruction/T02_surface

Limpiar una nube ya densa:
    .venv/bin/python -m scripts.pipelines.reconstruction.densify \
      --input artifacts/reconstruction/T02_surface/mvs/fused.ply \
      --output artifacts/reconstruction/T02_surface_prueba --voxel-size 0.01

--max-image-size limita la resolución MVS (2400). --voxel-size 0 omite submuestreo.
--region CX CY MEDIO_LADO ANGULO TOPE recorta en el sistema de la torre;
con entrada PLY requiere --sparse <carpeta_del_modelo_SfM>.
La salida debe ser nueva, fuera de la entrada. Escribe cleaned.ply y summary.json.
Ver opciones con --help.
"""

import argparse
from pathlib import Path

from src.pipelines.densify import densify_reconstruction


def main() -> None:
    """Toma la carpeta de reconstruct() o una nube .ply densa ya calculada."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Carpeta SfM o nube .ply."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Carpeta nueva o vacía."
    )
    parser.add_argument("--max-image-size", type=int, default=2400)
    parser.add_argument(
        "--voxel-size", type=float, default=0.0, help="0 = sin submuestreo."
    )
    parser.add_argument(
        "--sparse", type=Path, help="Modelo SfM; necesario con --region si --input es .ply."
    )
    parser.add_argument(
        "--region",
        type=float,
        nargs=5,
        metavar=("CX", "CY", "MEDIO_LADO", "ANGULO", "TOPE"),
        help="Recorta un cuadrado girado (sistema de la torre) antes de limpiar.",
    )
    args = parser.parse_args()
    region = None
    if args.region is not None:
        cx, cy, half_side, angle_deg, top = args.region
        region = dict(
            center=(cx, cy), half_side=half_side, angle_deg=angle_deg, top=top
        )
    summary_path = densify_reconstruction(
        args.input,
        args.output,
        max_image_size=args.max_image_size,
        voxel_size=args.voxel_size,
        sparse_dir=args.sparse.resolve() if args.sparse else None,
        region=region,
    )
    print(f"Resumen de la densificación: {summary_path}")


if __name__ == "__main__":
    main()
