"""Recortes SAHI con selección por estructura, compartidos por train e inferencia."""

from dataclasses import dataclass
from pathlib import Path

from src.utils.config import load_config

from .geometry import Window, cut_window, grid_windows
from .structure import dilate_mask, filter_small_components, prepare_mask

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config/crops/config.yaml"


@dataclass(frozen=True)
class CropConfig:
    window: int | None
    stride: int | None
    dilate_px: int
    min_component_area_px: int = 100

    @classmethod
    def from_file(cls, path: Path = DEFAULT_CONFIG):
        return cls(**load_config(path)["crop"])

    def __post_init__(self):
        if (self.window is None) != (self.stride is None):
            raise ValueError(
                "window y stride deben ser ambos null o enteros positivos."
            )
        if self.window is not None:
            if any(type(v) is not int or v <= 0 for v in (self.window, self.stride)):
                raise ValueError("window y stride deben ser enteros positivos.")
            if self.stride > self.window:
                raise ValueError("stride no puede superar window.")
        if type(self.dilate_px) is not int or self.dilate_px < 0:
            raise ValueError("dilate_px debe ser un entero no negativo.")
        if (
            type(self.min_component_area_px) is not int
            or self.min_component_area_px < 0
        ):
            raise ValueError("min_component_area_px debe ser un entero no negativo.")


@dataclass
class CropPlan:
    windows: list[Window]
    mask_status: str
    total_windows: int


class Cropper:
    def __init__(self, config: CropConfig | None = None):
        self.config = config or CropConfig.from_file()

    def plan(self, image_shape, structure_mask=None) -> CropPlan:
        """Planifica a escala original; si falta máscara, conserva toda la grilla."""
        height, width = image_shape
        cfg = self.config
        windows = grid_windows(width, height, cfg.window, cfg.stride)
        mask, status = prepare_mask(structure_mask, (height, width))
        if mask is None:
            return CropPlan(windows, status, len(windows))
        mask = filter_small_components(mask, cfg.min_component_area_px)
        if not mask.any():
            return CropPlan(windows, "empty", len(windows))
        dilated = dilate_mask(mask, cfg.dilate_px)
        selected = []
        for w in windows:
            if dilated[w.y0 : w.y0 + w.height, w.x0 : w.x0 + w.width].any():
                selected.append(w)
        return CropPlan(selected, status, len(windows))

    def extract(self, image, window: Window):
        return cut_window(image, window)

    def crop(self, image, structure_mask=None):
        """Entrega los recortes BGR como entrada al detector, sin coordenadas inversas."""
        for window in self.plan(image.shape[:2], structure_mask).windows:
            yield self.extract(image, window)
