"""Recortes SAHI compartidos por preparación e inferencia."""

from .cropper import CropConfig, Cropper, CropPlan
from .geometry import Window
__all__ = ["CropConfig", "CropPlan", "Cropper", "Window"]
