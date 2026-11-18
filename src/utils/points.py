"""Emparejamiento de detecciones puntuales en coordenadas de imagen."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def match_points(predictions, truth, radius):
    """Maximiza los aciertos dentro del radio y minimiza su distancia total.

    Devuelve pares (índice de predicción, índice de referencia, distancia).
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("El radio de emparejamiento debe ser positivo y finito")
    predicted = np.asarray(predictions, dtype=float).reshape(-1, 2)
    annotated = np.asarray(truth, dtype=float).reshape(-1, 2)
    if not np.isfinite(predicted).all() or not np.isfinite(annotated).all():
        raise ValueError("Los puntos deben ser finitos")

    pairs = []
    if len(predicted) and len(annotated):
        nearest, _ = cKDTree(annotated).query(predicted)
        candidates = np.flatnonzero(nearest <= radius)
        if len(candidates):
            distances = cdist(annotated, predicted[candidates])
            admissible = distances <= radius
            # Las columnas extra permiten dejar una referencia sin pareja.
            # Una pareja adicional vale más que cualquier mejora en distancias.
            penalty = min(distances.shape) + 1.0
            costs = np.full((len(annotated), len(candidates) + len(annotated)), penalty)
            candidate_costs = costs[:, : len(candidates)]
            candidate_costs.fill(2 * penalty)
            np.divide(distances, radius, out=candidate_costs, where=admissible)
            rows, columns = linear_sum_assignment(costs)
            pairs = sorted(
                (int(candidates[j]), int(i), float(distances[i, j]))
                for i, j in zip(rows, columns, strict=True)
                if j < len(candidates) and admissible[i, j]
            )

    return {
        "pairs": pairs,
        "tp": len(pairs),
        "fp": len(predicted) - len(pairs),
        "fn": len(annotated) - len(pairs),
    }
