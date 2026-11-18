"""Interfaces, tipos y modelos públicos del proyecto.

Los adaptadores se cargan al acceder a ellos para que importar las interfaces
no cargue las dependencias de inferencia. La fábrica se importa desde ``factory``.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .base import BaseModel
from .detection.base import BaseDetector, Detection
from .segmentation.base import BaseSegmenter, StructureMask

if TYPE_CHECKING:
    from .center_detection import CenterVotingDetector
    from .detection.rfdetr import RFDETRDetector
    from .detection.yolo import YOLODetector
    from .segmentation.rfdetr import RFDETRSegmenter
    from .segmentation.yolo import YOLOSegmenter

__all__ = [
    "BaseDetector",
    "BaseModel",
    "BaseSegmenter",
    "CenterVotingDetector",
    "Detection",
    "RFDETRDetector",
    "RFDETRSegmenter",
    "StructureMask",
    "YOLODetector",
    "YOLOSegmenter",
]

_ADAPTER_MODULES = {
    "CenterVotingDetector": ".center_detection",
    "RFDETRDetector": ".detection.rfdetr",
    "YOLODetector": ".detection.yolo",
    "RFDETRSegmenter": ".segmentation.rfdetr",
    "YOLOSegmenter": ".segmentation.yolo",
}


def __getattr__(name: str):
    if name not in _ADAPTER_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    adapter = getattr(import_module(_ADAPTER_MODULES[name], __name__), name)
    globals()[name] = adapter
    return adapter


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
