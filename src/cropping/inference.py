"""Inferencia sobre ventanas SAHI y combinación de cajas en la foto original."""

from sahi.postprocess.combine import GreedyNMMPostprocess
from sahi.prediction import ObjectPrediction

from src.models import Detection

from .cropper import CropConfig, Cropper


def predict_sliced(
    detector,
    image,
    structure_mask=None,
    *,
    crop_config: CropConfig | None = None,
    confidence: float = 0.25,
    batch_size: int = 4,
    merge_threshold: float = 0.5,
    **options,
) -> list[Detection]:
    """Usa los mismos recortes BGR del entrenamiento y devuelve cajas globales.

    El detector es el adaptador YOLO/RF-DETR del proyecto. SAHI genera las ventanas,
    desplaza las predicciones y combina duplicados con GREEDYNMM/IOS por clase.
    La máscara es opcional; nunca se altera el RGB ni se usan cajas reales.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size debe ser un entero positivo.")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence debe estar en [0, 1].")
    if not 0 <= merge_threshold <= 1:
        raise ValueError("merge_threshold debe estar en [0, 1].")
    cropper = Cropper(crop_config)
    windows = cropper.plan(image.shape[:2], structure_mask).windows
    predictions = []
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        crops = [cropper.extract(image, window) for window in batch]
        options.setdefault("imgsz", max(crops[0].shape[:2]))
        results = detector.predict_batch(crops, confidence=confidence, **options)
        if len(results) != len(batch):
            raise ValueError("El detector debe devolver un resultado por recorte.")
        for window, detections in zip(batch, results):
            for detection in detections:
                # Descarta cajas en el padding y limita las que tocan sus bordes.
                x1, y1, x2, y2 = detection.bbox
                box = [
                    max(0, x1),
                    max(0, y1),
                    min(window.width, x2),
                    min(window.height, y2),
                ]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                prediction = ObjectPrediction(
                    bbox=box,
                    score=detection.confidence,
                    category_id=detection.class_id,
                    shift_amount=[window.x0, window.y0],
                    full_shape=list(image.shape[:2]),
                )
                predictions.append(prediction.get_shifted_object_prediction())
    if not predictions:
        return []
    merged = GreedyNMMPostprocess(
        match_threshold=merge_threshold, match_metric="IOS", class_agnostic=False
    )(predictions)
    return [
        Detection(tuple(pred.bbox.to_xyxy()), pred.score.value, pred.category.id)
        for pred in merged
    ]
