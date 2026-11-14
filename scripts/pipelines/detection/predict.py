"""Detecta coating_loss con recortes SAHI y guarda cajas sobre la foto original."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cropping.cropper import DEFAULT_CONFIG  # noqa: E402
from src.pipelines.predict import predict_images  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Foto o carpeta.")
    parser.add_argument("--weights", required=True, help="Checkpoint del detector.")
    parser.add_argument(
        "--model-name", choices=("yolo-det", "rfdetr-det"), default="yolo-det"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/detection/predictions"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--masks", type=Path, help="Máscaras opcionales de estructura.")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--merge-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cpu", help="cpu, mps o 0 para CUDA.")
    parser.add_argument(
        "--no-sahi", action="store_true", help="Referencia sin recortes."
    )
    args = parser.parse_args()
    try:
        output = predict_images(
            model_name=args.model_name,
            weights=args.weights,
            source_dir=args.source,
            output_dir=args.output,
            imgsz=args.imgsz,
            confidence=args.confidence,
            device=args.device,
            crop_config=None if args.no_sahi else args.config,
            masks_dir=args.masks,
            batch_size=args.batch_size,
            merge_threshold=args.merge_threshold,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo ejecutar la detección: {exc}\n")
    print(f"Predicciones guardadas en: {output}")


if __name__ == "__main__":
    main()
