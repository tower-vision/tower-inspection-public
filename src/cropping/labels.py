"""Reglas para muestrear recortes de entrenamiento de Center Voting."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrainingCropConfig:
    add_cover_windows: bool = True
    neg_per_pos: float = 0.5
    neg_min_empty: int = 2
    seed: int = 0

    def __post_init__(self):
        if not np.isfinite(self.neg_per_pos) or self.neg_per_pos < 0:
            raise ValueError("neg_per_pos debe ser no negativo.")
        if type(self.neg_min_empty) is not int or self.neg_min_empty < 0:
            raise ValueError("neg_min_empty debe ser un entero no negativo.")
        if type(self.seed) is not int or type(self.add_cover_windows) is not bool:
            raise ValueError("seed debe ser entero y add_cover_windows booleano.")
