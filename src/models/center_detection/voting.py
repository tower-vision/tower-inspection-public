"""Conversión de las salidas del detector en votos y fusión de centros vecinos."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor


def decode_votes(
    logits: Tensor,
    offsets: Tensor,
    *,
    stride: int,
    confidence: float,
    image_size: tuple[int, int],
    scale_xy: tuple[float, float] = (1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Decodifica una grilla [H, W] y sus offsets [2, H, W] en píxeles (x, y).

    scale_xy lleva los votos de la entrada del modelo a la imagen de destino.
    image_size es el (ancho, alto) válido en esa imagen.
    """
    scores = logits.float().sigmoid()
    rows, cols = torch.where(scores >= confidence)
    cells = torch.stack((cols, rows), dim=1)
    displacements = offsets[:, rows, cols].T.float()
    votes = stride * (cells + displacements)

    if scale_xy != (1.0, 1.0):
        votes *= votes.new_tensor(scale_xy)
    width, height = image_size
    x, y = votes.unbind(dim=1)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return votes[inside].cpu().numpy(), scores[rows, cols][inside].cpu().numpy()


def merge_votes(votes: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    """Devuelve los índices elegidos por confianza, suprimiendo vecinos en el radio."""
    neighbors = cKDTree(votes)
    suppressed = np.zeros(len(votes), dtype=bool)
    keep = []
    for index in np.argsort(-scores, kind="stable"):
        if suppressed[index]:
            continue
        keep.append(index)
        suppressed[neighbors.query_ball_point(votes[index], radius)] = True
    return np.asarray(keep, dtype=int)
