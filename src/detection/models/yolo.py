from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .base import BaseDetector, Detection


class YOLODetector(BaseDetector):
    def __init__(self, model: Path | str):
        self.model = YOLO(model)

    def train(self, config: dict[str, Any], device: str) -> Path:
        self.model.train(**config, device=device)
        return Path(self.model.trainer.best)

    def predict(
        self,
        image: Path | str,
        confidence: float,
        **kwargs: Any,
    ) -> list[Detection]:
        result = self.model.predict(
            source=str(image),
            conf=confidence,
            **kwargs,
        )[0]

        boxes = result.boxes
        if boxes is None:
            return []

        return [
            Detection(
                bbox=tuple(coords),
                confidence=float(score),
                class_id=int(class_id),
            )
            for coords, score, class_id in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
            )
        ]

    def evaluate(
        self,
        data: Path | str,
        split: str,
        **kwargs: Any,
    ) -> dict[str, float]:
        metrics = self.model.val(
            data=str(data),
            split=split,
            **kwargs,
        )

        return {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        }
        
    def save_weights(self, destination: Path | str, name: str) -> None:
        self.model.save(Path(destination) / name)
