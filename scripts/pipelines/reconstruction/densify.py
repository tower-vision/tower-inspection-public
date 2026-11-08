"""Densifica (MVS) y malla una reconstrucción; las rutas se resuelven desde el cwd."""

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
    parser.add_argument("--poisson-depth", type=int, default=10)
    parser.add_argument("--density-quantile", type=float, default=0.05)
    args = parser.parse_args()
    summary_path = densify_reconstruction(
        args.input,
        args.output,
        max_image_size=args.max_image_size,
        voxel_size=args.voxel_size,
        poisson_depth=args.poisson_depth,
        density_quantile=args.density_quantile,
    )
    print(f"Resumen de la densificación: {summary_path}")


if __name__ == "__main__":
    main()
