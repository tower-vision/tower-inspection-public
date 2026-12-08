"""Inferencia de Center Voting por ventanas sobre fotos completas."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    """Ejecuta la inferencia en un proceso separado de COLMAP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--photos", type=Path, required=True, help="JSON de nombres y rutas de fotos."
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--merge-radius", type=float, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import pandas as pd
    from tqdm.auto import tqdm

    from src.cropping import Cropper
    from src.models.center_detection.inference import detect_centers, load_detector

    photos = json.loads(args.photos.read_text(encoding="utf-8"))
    model, cropper = load_detector(args.weights, device=args.device), Cropper()
    detections = pd.concat(
        [
            detect_centers(
                model, path, cropper, args.confidence, args.merge_radius
            ).assign(image_name=name)
            for name, path in tqdm(photos.items(), unit="foto")
        ],
        ignore_index=True,
    )
    detections.to_csv(args.output, index=False)


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
