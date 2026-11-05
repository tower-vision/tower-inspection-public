from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .base import BaseSegmenter, StructureMask


class YOLOSegmenter(BaseSegmenter):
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
    ) -> list[StructureMask]:
        result = self.model.predict(
            source=str(image),
            conf=confidence,
            **kwargs,
        )[0]

        masks = result.masks
        if masks is None:
            return []

        boxes = result.boxes
        return [
            StructureMask(
                polygon=[(float(x), float(y)) for x, y in polygon],
                confidence=float(score),
                class_id=int(class_id),
            )
            for polygon, score, class_id in zip(
                masks.xy,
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
            "precision": float(metrics.seg.mp),
            "recall": float(metrics.seg.mr),
            "map50": float(metrics.seg.map50),
            "map50_95": float(metrics.seg.map),
        }

    def save_weights(self, destination: Path | str, name: str) -> None:
        self.model.save(Path(destination) / name)
