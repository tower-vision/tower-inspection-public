r"""Predice una imagen y guarda las máscaras de estructura con un checkpoint local.
Desde la raíz:
    .venv/bin/python scripts/pipelines/segmentation/predict.py --image foto.jpg \
      --weights artifacts/segmentation/yolo11l_seg_1056_seed42/weights/best.pt

Usar otro checkpoint o cambiar la salida:
    .venv/bin/python scripts/pipelines/segmentation/predict.py --image foto.jpg \
      --weights artifacts/segmentation/yolo26x_seg_1056_seed42/weights/best.pt \
      --output artifacts/segmentation/predictions --confidence 0.25

Usar un checkpoint de RF-DETR-Seg:
    .venv/bin/python scripts/pipelines/segmentation/predict.py --image foto.jpg \
      --model-name rfdetr-seg --device mps \
      --weights artifacts/segmentation/rfdetr_medium_seg_1056_seed42/checkpoint_best_total.pth
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.predict import predict_images


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--model-name", choices=("yolo-seg", "rfdetr-seg"), default="yolo-seg"
    )
    parser.add_argument(
        "--weights", required=True, type=Path, help="Ruta al checkpoint local."
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/segmentation/predictions"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1056,
        help="Resolución de entrada (1056 px por defecto).",
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps o 0 para CUDA.")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"No existe la imagen: {args.image}")
    if not args.weights.is_file():
        parser.error(f"No existe el checkpoint: {args.weights}")
    try:
        output = predict_images(
            model_name=args.model_name,
            weights=args.weights,
            source_dir=args.image,
            output_dir=args.output,
            imgsz=args.imgsz,
            confidence=args.confidence,
            device=args.device,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo predecir la imagen: {exc}\n")
    print(f"Predicción guardada en: {output}")


if __name__ == "__main__":
    main()
