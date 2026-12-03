from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ..models.factory import create_model
from ..utils.images import read_image, write_image


def predict_images(
    model_name: str,
    weights: Path | str,
    source_dir: Path | str,
    output_dir: Path | str,
    imgsz: int,
    confidence: float,
    *,
    device: str = "cpu",
) -> Path:
    """Guarda las máscaras de estructura dibujadas sobre cada imagen."""
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if not source_dir.exists():
        raise FileNotFoundError(f"No existe la ruta de entrada: {source_dir}")

    input_dir = source_dir.parent if source_dir.is_file() else source_dir
    if input_dir == output_dir:
        raise ValueError("La carpeta de salida debe ser distinta de la entrada.")

    extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
    paths = [source_dir] if source_dir.is_file() else source_dir.rglob("*")
    images = sorted(
        path
        for path in paths
        if path.is_file()
        and path.suffix.lower() in extensions
        and not (
            output_dir.is_relative_to(input_dir) and path.is_relative_to(output_dir)
        )
    )
    if not images:
        raise ValueError(f"No se encontraron imágenes en: {source_dir}")

    model = create_model(model_name, weights, device=device)
    output_dir.mkdir(parents=True, exist_ok=True)

    for image in tqdm(images, desc="Prediciendo", unit="foto"):
        pixels = read_image(image)
        options = {} if model_name.startswith("rfdetr-") else {"device": device}
        predictions = model.predict(
            image=pixels, confidence=confidence, imgsz=imgsz, **options
        )
        for prediction in predictions:
            color = (0, 200, 0)
            polygon = np.asarray(prediction.polygon, dtype=np.int32)
            if len(polygon) < 3:
                continue
            overlay = pixels.copy()
            cv2.fillPoly(overlay, [polygon], color)
            cv2.addWeighted(overlay, 0.3, pixels, 0.7, 0, dst=pixels)
            cv2.polylines(pixels, [polygon], True, color, 2)
            anchor = tuple(map(int, polygon[0]))
            label = f"{prediction.class_id}: {prediction.confidence:.2f}"
            cv2.putText(pixels, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        destination = output_dir / image.relative_to(input_dir)
        write_image(destination, pixels)

    return output_dir
