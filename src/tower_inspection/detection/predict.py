"""Run a trained detector on photos. Boxes come back in pixels of the ORIGINAL image."""

from __future__ import annotations

from pathlib import Path

from .config import resolve_device


def predict_images(weights: Path, paths: list[Path], imgsz: int, conf: float, iou: float,
                   device: str = "auto") -> list[dict]:
    """One dict per path, same order:
    {'path', 'width', 'height', 'boxes': [{'xyxy': [x0,y0,x1,y1], 'conf': float}]}.
    width/height are what the model saw; the caller compares them with the inventory
    (a mismatch means EXIF rotation or a resized copy, and the boxes must not be used).
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out = []
    for p in paths:
        r = model.predict(source=str(p), imgsz=imgsz, conf=conf, iou=iou,
                          device=resolve_device(device), verbose=False)[0]
        h, w = r.orig_shape
        boxes = [{"xyxy": [float(v) for v in xy], "conf": float(c)}
                 for xy, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        out.append({"path": p, "width": int(w), "height": int(h), "boxes": boxes})
    return out
