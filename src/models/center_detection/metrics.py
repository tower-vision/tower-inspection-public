"""Precisión media para centros predichos, análoga a la AP de COCO."""

import numpy as np
from scipy.spatial import cKDTree


def _in_regions(points: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Marca los puntos que caen dentro de alguna caja x0, y0, x1, y1."""
    if not len(points) or regions is None or not len(regions):
        return np.zeros(len(points), dtype=bool)
    x, y = points[:, :1], points[:, 1:2]
    inside = (regions[:, 0] <= x) & (x < regions[:, 2]) & (regions[:, 1] <= y) & (y < regions[:, 3])
    return inside.any(axis=1)


def point_matches(predictions, scores, truth, radius, ignore_regions=None):
    """Empareja por confianza decreciente, como COCO, cada predicción con el
    centro anotado libre más cercano a menos de `radius` píxeles.

    Devuelve las confianzas y una etiqueta por predicción: 1 acierto, 0 falso
    positivo y -1 si cae sin pareja en una zona dudosa (no cuenta).
    """
    predicted = np.asarray(predictions, dtype=float).reshape(-1, 2)
    annotated = np.asarray(truth, dtype=float).reshape(-1, 2)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    labels = np.zeros(len(predicted), dtype=int)
    free = np.ones(len(annotated), dtype=bool)
    tree = cKDTree(annotated) if len(annotated) else None
    for index in order:
        if tree is None:
            break
        near = tree.query_ball_point(predicted[index], radius)
        near = [j for j in near if free[j]]
        if near:
            distances = np.linalg.norm(annotated[near] - predicted[index], axis=1)
            free[near[int(np.argmin(distances))]] = False
            labels[index] = 1
    doubtful = (labels == 0) & _in_regions(predicted, ignore_regions)
    labels[doubtful] = -1
    return scores, labels


def average_precision(scores, labels, n_truth: int) -> float:
    """AP con precisión interpolada en 101 niveles de recall (COCO)."""
    keep = labels >= 0
    scores, labels = np.asarray(scores)[keep], np.asarray(labels)[keep]
    if n_truth == 0 or not len(scores):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    hits = labels[order]
    tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
    recall, precision = tp / n_truth, tp / (tp + fp)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    levels = np.linspace(0, 1, 101)
    index = np.searchsorted(recall, levels, side="left")
    return float(np.where(index < len(precision), precision[np.minimum(index, len(precision) - 1)], 0).mean())
