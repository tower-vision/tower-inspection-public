"""Detection config with defaults, so a missing key never fails silently later."""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULTS = {
    "model": "yolo11n.pt", "imgsz": 1280, "epochs": 100, "batch": 4, "patience": 30,
    "device": "auto", "seed": 0, "workers": 2,
    "propose_conf": 0.15, "propose_iou": 0.5, "eval_conf": 0.001, "eval_iou": 0.6,
}


def load_config(path: Path | None, overrides: dict | None = None) -> dict:
    cfg = dict(DEFAULTS)
    if path and Path(path).exists():
        cfg.update(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def resolve_device(device: str) -> str:
    """'auto' -> cuda / mps / cpu (needs torch; imported lazily)."""
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
