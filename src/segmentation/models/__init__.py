"""Interfaces e implementaciones de modelos de segmentación."""

from .base import BaseSegmenter, StructureMask
from .yolo import YOLOSegmenter

__all__ = ["BaseSegmenter", "StructureMask", "YOLOSegmenter"]
