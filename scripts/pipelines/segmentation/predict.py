r"""Predice una imagen y guarda las máscaras dibujadas con YOLO11l por defecto.
Desde la raíz:
    .venv/bin/python scripts/pipelines/segmentation/predict.py --image foto.jpg

Usar otro checkpoint o cambiar la salida:
    .venv/bin/python scripts/pipelines/segmentation/predict.py --image foto.jpg \
      --weights weights/segmentation/yolo26x_seg_1024_seed42/best.pt \
      --output artifacts/segmentation/predictions --confidence 0.25

Usar RF-DETR-Seg Medium preentrenado:
    .venv/bin/python scripts/pipelines/segmentation/predict.py --image foto.jpg \
      --model-name rfdetr-seg --device mps
Para usar un entrenamiento propio, agregar --weights <checkpoint.pth>.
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
        "--weights", help="Checkpoint local o alias de variante RF-DETR."
    )
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/segmentation/predictions")
    parser.add_argument(
        "--imgsz", type=int, help="Resolución: por defecto 1024 en YOLO y 1008 en RF-DETR."
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps o 0 para CUDA.")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"No existe la imagen: {args.image}")
    is_rfdetr = args.model_name == "rfdetr-seg"
    weights = args.weights or (
        "rfdetr-seg-medium"
        if is_rfdetr
        else ROOT / "weights/segmentation/yolo11l_seg_1024_seed42/weights/best.pt"
    )
    imgsz = args.imgsz if args.imgsz is not None else (1008 if is_rfdetr else 1024)
    try:
        output = predict_images(
            model_name=args.model_name,
            weights=weights,
            source_dir=args.image,
            output_dir=args.output,
            imgsz=imgsz,
            confidence=args.confidence,
            device=args.device,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo predecir la imagen: {exc}\n")
    print(f"Predicción guardada en: {output}")


if __name__ == "__main__":
    main()
