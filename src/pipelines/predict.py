import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ..cropping import CropConfig, predict_sliced
from ..cropping.cropper import DEFAULT_CONFIG
from ..cropping.structure import load_structure_mask
from ..models import Detection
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
    crop_config: Path | str | None = DEFAULT_CONFIG,
    masks_dir: Path | str | None = None,
    batch_size: int = 4,
    merge_threshold: float = 0.5,
) -> Path:
    """
    Guarda imágenes anotadas y cajas JSON; detección usa SAHI por defecto.

    crop_config=None ejecuta una pasada sin recortar. La segmentación conserva
    su inferencia habitual. masks_dir filtra las ventanas de detección si se indica.

    Args:
        model_name (str): Nombre del modelo de detección o segmentación.
        weights (Path | str): Ruta o nombre de los pesos del modelo.
        source_dir (Path | str): Imagen o carpeta de imágenes de entrada.
        output_dir (Path | str): Carpeta donde se guardan los resultados.
            Se conserva la estructura de subcarpetas de entrada.
        imgsz (int): Tamaño de entrada de las imágenes en píxeles.
        confidence (float): Umbral mínimo de confianza de las predicciones.

    Returns:
        Path: Ruta absoluta a la carpeta con las imágenes procesadas.
    """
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

    is_detection = model_name in {
        "yolo-det",
        "yolo-detector",
        "rfdetr-det",
        "rfdetr-detector",
    }
    sliced = crop_config is not None and is_detection
    settings = CropConfig.from_file(Path(crop_config)) if sliced else None
    model = create_model(model_name, weights, device=device)
    output_dir.mkdir(parents=True, exist_ok=True)

    for image in tqdm(images, desc="Prediciendo", unit="foto"):
        pixels = read_image(image)
        options = {} if model_name.startswith("rfdetr-") else {"device": device}
        if model_name in {"rfdetr-det", "rfdetr-detector"}:
            options["antialias"] = True
        if sliced:
            mask = load_structure_mask(image, masks_dir)
            predictions = predict_sliced(
                model,
                pixels,
                mask,
                crop_config=settings,
                confidence=confidence,
                imgsz=imgsz,
                batch_size=batch_size,
                merge_threshold=merge_threshold,
                **options,
            )
        else:
            predictions = model.predict(
                image=pixels, confidence=confidence, imgsz=imgsz, **options
            )
        for prediction in predictions:
            color = (0, 200, 0)
            if isinstance(prediction, Detection):
                x1, y1, x2, y2 = map(round, prediction.bbox)
                cv2.rectangle(pixels, (x1, y1), (x2, y2), color, 2)
                anchor = (x1, max(15, y1 - 5))
            else:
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
        if is_detection:
            destination.with_suffix(destination.suffix + ".json").write_text(
                json.dumps(
                    [
                        {
                            "bbox": [float(v) for v in item.bbox],
                            "confidence": float(item.confidence),
                            "class_id": int(item.class_id),
                        }
                        for item in predictions
                    ],
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    return output_dir
