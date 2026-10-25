"""Evaluate a trained detector on a split of a versioned export."""

from __future__ import annotations

import json
from pathlib import Path

from .config import resolve_device


def evaluate(weights: Path, dataset_dir: Path, split: str, cfg: dict, out_dir: Path) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(data=str((dataset_dir / "dataset.yaml").resolve()), split=split,
                  imgsz=int(cfg["imgsz"]), conf=float(cfg["eval_conf"]), iou=float(cfg["eval_iou"]),
                  device=resolve_device(cfg["device"]), plots=True,
                  project=str(out_dir.resolve()), name=f"eval_{split}", exist_ok=True, verbose=False)
    res = {
        "split": split, "dataset": dataset_dir.name, "weights": str(weights),
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "AP50": float(m.box.map50), "AP50-95": float(m.box.map),
        "note": "Computed by Ultralytics at conf=%s, IoU(nms)=%s. Few images: treat as indicative."
                % (cfg["eval_conf"], cfg["eval_iou"]),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
