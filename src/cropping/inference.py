"""Detección sobre recortes ya seleccionados por la segmentación."""

from itertools import islice


def predict_crops(detector, crops, confidence=0.25, batch_size=4, **options):
    """Entrega (recorte, detecciones) por entrada; las cajas son locales al recorte.

    `crops` puede ser el generador de Cropper.crop(). No segmenta, carga pesos ni
    guarda archivos: esas tareas corresponden al pipeline que lo utiliza.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size debe ser un entero positivo.")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence debe estar en [0, 1].")
    crops = iter(crops)
    while batch := list(islice(crops, batch_size)):
        options.setdefault("imgsz", max(batch[0].shape[:2]))
        predictions = detector.predict_batch(batch, confidence=confidence, **options)
        if len(predictions) != len(batch):
            raise ValueError("El detector debe devolver un resultado por recorte.")
        yield from zip(batch, predictions)
